#!/usr/bin/env python3
"""
Run Tool-use experiments with pre-rendered prompts.

Experiments:
- Thompson Sampling x 3 budgets (tight/medium/loose)
- Fixed policies (T0, A1, T3, T4, T5, T6) x 1
- Random x 1

Total: 3 + 6 + 1 = 10 experiments
"""

import argparse
import os
import subprocess

import yaml

BUDGETS = {
    "tight": 1500,
    "medium": 2000,
    "loose": 3000,
}

TS_SELECTOR = "thompson_sampling"

BASELINE_SELECTORS = {
    "t0": "fixed_T0_RawPrompt",
    "a1": "fixed_A1_RecencyTruncate",
    "t3": "fixed_T3_ToolSchemaPinned",
    "t4": "fixed_T4_LastNToolOutputs",
    "t5": "fixed_T5_ToolTraceCompression",
    "t6": "fixed_T6_ToolStateLedger",
    "random": "random",
}


def make_base_config(prerendered_dir, output_dir, exp_name, budget_value):
    return {
        "data": {
            "prerendered_dir": prerendered_dir,
            "train_samples": 5000,
            "eval_samples": None,
        },
        "experiment": {
            "mode": "train_then_test",
            "checkpoint_every": 100,
            "seed": 42,
        },
        "llm": {
            "backend": "bedrock",
            "model": "claude-sonnet-4.5",
            "region_name": "us-east-1",
            "max_new_tokens": 300,
            "temperature": 0.0,
        },
        "reward": {
            "type": "f1",
            "success_threshold": 0.5,
        },
        "budget": {
            "max_tokens": 4096,
            "target_tokens": budget_value,
        },
        "selectors": [],
        "output": {
            "results_dir": os.path.join(output_dir, exp_name),
        },
    }


def add_ts_selector(config):
    config["selectors"].append({
        "type": "thompson_sampling",
        "enabled": True,
        "config": {
            "dual_lr": 0.001,
            "success_threshold": 0.5,
            "normalize_cost": True,
            "lambda_init": 0.0,
            "lambda_max": 10.0,
            "seed": 42,
        },
    })


def add_fixed_selector(config, policy_name):
    config["selectors"].append({
        "type": "fixed",
        "enabled": True,
        "fixed_policy": policy_name,
    })


def add_random_selector(config):
    config["selectors"].append({
        "type": "random",
        "enabled": True,
        "seed": 42,
    })


def save_config(config, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def run_experiment(config_path, exp_name):
    print(f"\n{'='*60}")
    print(f"Running: {exp_name}")
    print(f"{'='*60}")

    cmd = [
        "python", "experiments/tool/run_experiment.py",
        "--config", config_path,
    ]
    result = subprocess.run(
        cmd, cwd="/fsx/rsunam/dcm",
        env={**os.environ, "PYTHONPATH": "/fsx/rsunam/dcm"},
    )
    if result.returncode != 0:
        print(f"FAILED: {exp_name}")
        return False
    print(f"DONE: {exp_name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Run pre-rendered tool experiments")
    parser.add_argument("--prerendered-dir", default="data/toolbench/prerendered")
    parser.add_argument("--output-dir", default="experiment_results/tool/prerendered")
    parser.add_argument("--budgets", nargs="+", choices=list(BUDGETS.keys()),
                        default=list(BUDGETS.keys()))
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_dir = "experiments/tool/configs_generated"
    experiments = []

    # TS x budgets
    for budget_key in args.budgets:
        exp_name = f"ts_{budget_key}"
        config = make_base_config(
            args.prerendered_dir, args.output_dir, exp_name, BUDGETS[budget_key],
        )
        add_ts_selector(config)
        config_path = os.path.join(config_dir, f"{exp_name}.yaml")
        save_config(config, config_path)
        experiments.append((exp_name, config_path))

    # Baselines x 1
    if not args.skip_baselines:
        for key, selector_type in BASELINE_SELECTORS.items():
            exp_name = key
            config = make_base_config(
                args.prerendered_dir, args.output_dir, exp_name, BUDGETS["medium"],
            )
            if selector_type == "random":
                add_random_selector(config)
            else:
                policy_name = selector_type.replace("fixed_", "")
                add_fixed_selector(config, policy_name)
            config_path = os.path.join(config_dir, f"{exp_name}.yaml")
            save_config(config, config_path)
            experiments.append((exp_name, config_path))

    print(f"\nExperiments to run ({len(experiments)}):")
    for name, _ in experiments:
        print(f"  - {name}")

    if args.dry_run:
        print("\nDry run -- configs generated, not running.")
        return

    results = {}
    for exp_name, config_path in experiments:
        results[exp_name] = run_experiment(config_path, exp_name)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for exp_name, success in results.items():
        print(f"  {'OK' if success else 'FAILED'}: {exp_name}")


if __name__ == "__main__":
    main()
