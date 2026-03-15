#!/usr/bin/env python3
"""
Run QA experiments with pre-rendered prompts.

Experiments:
- Thompson Sampling × 3 budgets (tight/medium/loose) — budget_target affects arm selection
- Fixed policies (Q0, Q2, Q3, Q5) × 1 — budget_target doesn't affect fixed selection
- Random × 1 — budget_target doesn't affect random selection

Total: 3 + 4 + 1 = 8 experiments
"""

import argparse
import os
import subprocess

import yaml

# Budget configurations (only meaningful for Thompson Sampling)
BUDGETS = {
    'tight': 650,
    'medium': 800,
    'loose': 1500,
}

# Selectors that vary with budget
TS_SELECTOR = 'thompson_sampling'

# Selectors that are budget-independent (run once at medium)
BASELINE_SELECTORS = {
    'q0': 'fixed_Q0_RawPrompt',
    'q2': 'fixed_Q2_FixedTopKEvidence',
    'q3': 'fixed_Q3_EntityPinning',
    'q5': 'fixed_Q5_EvidenceSummarization',
    'random': 'random',
}


def make_base_config(prerendered_dir, output_dir, exp_name, budget_value):
    """Create base config shared by all experiments."""
    return {
        'data': {
            'train_path': 'data/2wikimultihop/train.json',
            'test_path': 'data/2wikimultihop/dev.json',
            'train_samples': 5000,
            'test_samples': 200,
            'prerendered_dir': prerendered_dir,
            'use_prerendered': True,
        },
        'experiment': {
            'mode': 'train_then_test',
            'checkpoint_every': 100,
            'seed': 42,
        },
        'llm': {
            'backend': 'bedrock',
            'model': 'claude-sonnet-4.5',
            'region_name': 'us-east-1',
            'max_new_tokens': 200,
            'temperature': 0.0,
        },
        'reward': {
            'type': 'f1',
            'success_threshold': 0.5,
        },
        'budget': {
            'max_tokens': 4096,
            'target_tokens': budget_value,
        },
        'policies': [
            {'name': 'Q0_RawPrompt', 'enabled': True},
            {'name': 'Q2_FixedTopKEvidence', 'enabled': True,
             'hyperparams': {'top_k': 3, 'scoring_method': 'keyword'}},
            {'name': 'Q3_EntityPinning', 'enabled': True,
             'hyperparams': {
                 'max_pinned_lines': 15, 'recency_ratio': 0.3,
                 'use_llm_extraction': False,
             }},
            {'name': 'Q5_EvidenceSummarization', 'enabled': True,
             'hyperparams': {
                 'verbatim_last_k': 2, 'summary_ratio': 0.3,
                 'use_llm_summarization': False,
             }},
        ],
        'selectors': [],
        'output': {
            'results_dir': os.path.join(output_dir, exp_name),
            'save_individual_results': True,
            'save_final_only': False,
            'save_rendered_prompts': False,
        },
    }


def add_ts_selector(config):
    config['selectors'].append({
        'type': 'thompson_sampling',
        'enabled': True,
        'config': {
            'dual_lr': 0.001,
            'success_threshold': 0.5,
            'normalize_cost': True,
            'lambda_init': 0.0,
            'lambda_max': 10.0,
            'seed': 42,
        },
    })


def add_fixed_selector(config, policy_name):
    config['selectors'].append({
        'type': 'fixed',
        'enabled': True,
        'fixed_policy': policy_name,
    })


def add_random_selector(config):
    config['selectors'].append({
        'type': 'random',
        'enabled': True,
        'seed': 42,
    })


def save_config(config, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def run_experiment(config_path, exp_name):
    print(f"\n{'='*80}")
    print(f"Running: {exp_name}")
    print(f"{'='*80}")

    cmd = [
        'python', 'experiments/qa/run_experiment.py',
        '--config', config_path,
    ]
    result = subprocess.run(
        cmd, cwd='/fsx/rsunam/dcm',
        env={**os.environ, 'PYTHONPATH': '/fsx/rsunam/dcm'},
    )

    if result.returncode != 0:
        print(f"FAILED: {exp_name}")
        return False
    print(f"DONE: {exp_name}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Run pre-rendered QA experiments')
    parser.add_argument('--prerendered-dir', type=str,
                        default='data/2wikimultihop/prerendered')
    parser.add_argument('--output-dir', type=str,
                        default='experiment_results/qa/prerendered')
    parser.add_argument('--budgets', nargs='+', choices=list(BUDGETS.keys()),
                        default=list(BUDGETS.keys()),
                        help='Budget levels for Thompson Sampling')
    parser.add_argument('--skip-baselines', action='store_true',
                        help='Skip fixed-policy and random baselines')
    parser.add_argument('--dry-run', action='store_true',
                        help='Generate configs but do not run experiments')
    args = parser.parse_args()

    config_dir = 'experiments/qa/configs_generated'
    experiments = []

    # Thompson Sampling × budgets
    for budget_key in args.budgets:
        exp_name = f"ts_{budget_key}"
        config = make_base_config(
            args.prerendered_dir, args.output_dir, exp_name, BUDGETS[budget_key],
        )
        add_ts_selector(config)
        config_path = os.path.join(config_dir, f'{exp_name}.yaml')
        save_config(config, config_path)
        experiments.append((exp_name, config_path))

    # Baselines × 1 (budget-independent, run train+test for completeness)
    if not args.skip_baselines:
        for key, selector_type in BASELINE_SELECTORS.items():
            exp_name = key
            config = make_base_config(
                args.prerendered_dir, args.output_dir, exp_name, BUDGETS['medium'],
            )
            if selector_type == 'random':
                add_random_selector(config)
            else:
                policy_name = selector_type.replace('fixed_', '')
                add_fixed_selector(config, policy_name)
            config_path = os.path.join(config_dir, f'{exp_name}.yaml')
            save_config(config, config_path)
            experiments.append((exp_name, config_path))

    print(f"\nExperiments to run ({len(experiments)}):")
    for exp_name, _ in experiments:
        print(f"  - {exp_name}")

    if args.dry_run:
        print("\nDry run — configs generated, not running.")
        return

    results = {}
    for exp_name, config_path in experiments:
        results[exp_name] = run_experiment(config_path, exp_name)

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    for exp_name, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {status}: {exp_name}")


if __name__ == '__main__':
    main()
