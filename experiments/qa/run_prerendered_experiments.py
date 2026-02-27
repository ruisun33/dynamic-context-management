#!/usr/bin/env python3
"""
Run QA experiments with pre-rendered prompts.

This script runs all combinations of:
- Selectors: Thompson Sampling, Fixed policies (Q0, Q2, Q3, Q5), Random
- Budgets: Tight (650), Medium (800), Loose (1500)

Total: 6 selectors × 3 budgets = 18 experiments
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Budget configurations
BUDGETS = {
    'tight': 650,
    'medium': 800,
    'loose': 1500,
}

# Selector configurations
SELECTORS = {
    'ts': 'thompson_sampling',
    'q0': 'fixed_Q0_RawPrompt',
    'q2': 'fixed_Q2_FixedTopKEvidence',
    'q3': 'fixed_Q3_EntityPinning',
    'q5': 'fixed_Q5_EvidenceSummarization',
    'random': 'random',
}


def create_config(selector_key, budget_key, prerendered_dir, output_dir, exp_name):
    """Create a config dictionary for a specific experiment."""

    selector_type = SELECTORS[selector_key]
    budget_value = BUDGETS[budget_key]

    # Create unique output directory for this experiment
    exp_output_dir = os.path.join(output_dir, exp_name)

    config = {
        'data': {
            'train_path': 'data/2wikimultihop/train.json',
            'test_path': 'data/2wikimultihop/dev.json',
            'train_samples': 5000,
            'test_samples': 200,
            # Pre-rendered data paths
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
            'model': 'claude-sonnet-4.5',  # Using Sonnet for high-quality QA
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
             'hyperparams': {'max_pinned_lines': 15, 'recency_ratio': 0.3, 'use_llm_extraction': False}},
            {'name': 'Q5_EvidenceSummarization', 'enabled': True,
             'hyperparams': {'verbatim_last_k': 2, 'summary_ratio': 0.3, 'use_llm_summarization': False}},
        ],
        'selectors': [],
        'output': {
            'results_dir': exp_output_dir,
            'save_individual_results': True,
            'save_final_only': False,
            'save_rendered_prompts': False,  # Already pre-rendered
        },
    }

    # Add selector configuration
    if selector_type == 'thompson_sampling':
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
            }
        })
    elif selector_type.startswith('fixed_'):
        policy_name = selector_type.replace('fixed_', '')
        config['selectors'].append({
            'type': 'fixed',  # Use 'fixed' not 'fixed_policy'
            'enabled': True,
            'fixed_policy': policy_name,  # Policy name at top level
        })
    elif selector_type == 'random':
        config['selectors'].append({
            'type': 'random',
            'enabled': True,
            'seed': 42,  # Seed at top level for random
        })

    return config


def save_config(config, filepath):
    """Save config to YAML file."""
    import yaml
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return filepath


def run_experiment(config_path, exp_name):
    """Run a single experiment."""
    print(f"\n{'='*80}")
    print(f"Running: {exp_name}")
    print(f"{'='*80}")

    cmd = [
        'python', 'experiments/qa/run_experiment.py',
        '--config', config_path,
    ]

    repo_root = str(Path(__file__).parent.parent.parent)
    result = subprocess.run(cmd, cwd=repo_root, env={**os.environ, 'PYTHONPATH': repo_root})

    if result.returncode != 0:
        print(f"❌ Experiment failed: {exp_name}")
        return False
    else:
        print(f"✅ Experiment completed: {exp_name}")
        return True


def main():
    parser = argparse.ArgumentParser(description='Run pre-rendered QA experiments')
    parser.add_argument('--prerendered-dir', type=str,
                       default='data/2wikimultihop/prerendered',
                       help='Directory containing pre-rendered prompts')
    parser.add_argument('--output-dir', type=str,
                       default='experiment_results/qa/prerendered',
                       help='Output directory for results')
    parser.add_argument('--selectors', nargs='+', choices=list(SELECTORS.keys()),
                       default=list(SELECTORS.keys()),
                       help='Which selectors to run')
    parser.add_argument('--budgets', nargs='+', choices=list(BUDGETS.keys()),
                       default=list(BUDGETS.keys()),
                       help='Which budgets to run')
    parser.add_argument('--dry-run', action='store_true',
                       help='Generate configs but do not run experiments')

    args = parser.parse_args()

    # Create config directory
    config_dir = 'experiments/qa/configs_prerendered'
    os.makedirs(config_dir, exist_ok=True)

    # Generate all experiment combinations
    experiments = []
    for budget_key in args.budgets:
        for selector_key in args.selectors:
            exp_name = f"{selector_key}_{budget_key}"

            # Create config
            config = create_config(
                selector_key,
                budget_key,
                args.prerendered_dir,
                args.output_dir,
                exp_name
            )

            # Save config
            config_path = os.path.join(config_dir, f'{exp_name}.yaml')
            save_config(config, config_path)

            experiments.append((exp_name, config_path))
            print(f"Generated config: {exp_name} -> {config_path}")

    print(f"\n{'='*80}")
    print(f"Total experiments to run: {len(experiments)}")
    print(f"{'='*80}")

    if args.dry_run:
        print("\nDry run mode - configs generated but not running experiments")
        return

    # Run all experiments
    results = {}
    for exp_name, config_path in experiments:
        success = run_experiment(config_path, exp_name)
        results[exp_name] = success

    # Summary
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")

    successful = sum(1 for v in results.values() if v)
    failed = len(results) - successful

    print(f"✅ Successful: {successful} / {len(results)}")
    print(f"❌ Failed: {failed} / {len(results)}")

    if failed > 0:
        print("\nFailed experiments:")
        for exp_name, success in results.items():
            if not success:
                print(f"  - {exp_name}")


if __name__ == '__main__':
    main()
