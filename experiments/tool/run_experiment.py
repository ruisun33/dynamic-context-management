#!/usr/bin/env python
"""
Tool-use policy selection experiment runner.

Mirrors the QA experiment runner but adapted for ToolBench data.
Supports pre-rendered prompts, Thompson Sampling, fixed and random baselines.
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dcm.answer_parsing import extract_answer_xml
from dcm.bandits import FixedPolicyBaseline, PDTSConfig, PrimalDualTS, RandomPolicyBaseline
from dcm.llm.bedrock import BedrockBackend
from dcm.metrics import exact_match, f1_score
from dcm.tokenizer import count_tokens


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_prerendered_data(prerendered_dir: str, split: str) -> Dict[str, Dict[str, dict]]:
    """Load pre-rendered prompts for all policies in a split."""
    split_dir = os.path.join(prerendered_dir, split)
    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"Pre-rendered directory not found: {split_dir}")

    prerendered = {}
    for fname in os.listdir(split_dir):
        if not fname.endswith(".json"):
            continue
        policy_name = fname.replace(".json", "")
        filepath = os.path.join(split_dir, fname)
        with open(filepath) as f:
            data = json.load(f)
        prerendered[policy_name] = {s["_id"]: s for s in data if "tokens" in s}
        print(f"  Loaded {len(prerendered[policy_name])} pre-rendered prompts for {policy_name} ({split})")

    return prerendered


def initialize_selector(selector_cfg: dict, arm_names: List[str], budget_config: dict):
    selector_type = selector_cfg["type"]

    if selector_type == "fixed":
        policy_name = selector_cfg["fixed_policy"]
        return FixedPolicyBaseline(policy_name), f"fixed_{policy_name}"

    elif selector_type == "random":
        seed = selector_cfg.get("seed", 0)
        return RandomPolicyBaseline(
            arms=arm_names,
            budget_max=budget_config["max_tokens"],
            seed=seed,
        ), "random"

    elif selector_type == "thompson_sampling":
        ts_config = selector_cfg["config"]
        pdts_cfg = PDTSConfig(
            budget_max=budget_config["max_tokens"],
            budget_target=budget_config["target_tokens"],
            dual_lr=ts_config.get("dual_lr", 0.001),
            success_threshold=ts_config.get("success_threshold", 0.5),
            normalize_cost=ts_config.get("normalize_cost", True),
            lambda_init=ts_config.get("lambda_init", 0.0),
            lambda_max=ts_config.get("lambda_max", 10.0),
            seed=ts_config.get("seed", 0),
        )
        return PrimalDualTS(arms=arm_names, cfg=pdts_cfg), "thompson_sampling"

    raise ValueError(f"Unknown selector type: {selector_type}")


def compute_reward(prediction: str, gold_answer: str, reward_type: str) -> float:
    parsed = extract_answer_xml(prediction)
    if not parsed:
        parsed = prediction.strip()

    if reward_type in ("em", "exact_match"):
        return exact_match(parsed, gold_answer)
    elif reward_type in ("f1", "f1_score"):
        return f1_score(parsed, gold_answer)
    elif reward_type == "hybrid":
        return max(exact_match(parsed, gold_answer), f1_score(parsed, gold_answer))
    raise ValueError(f"Unknown reward type: {reward_type}")


def get_checkpoint_path(results_dir: str, selector_name: str, mode: str) -> str:
    return os.path.join(results_dir, f"checkpoint_{selector_name}_{mode}.pkl")


def save_checkpoint(path, selector, results, idx, phase):
    with open(path, "wb") as f:
        pickle.dump({"selector": selector, "results": results, "current_idx": idx, "phase": phase}, f)


def load_checkpoint(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def run_one_sample(
    sample_id: str,
    selector,
    prerendered_data: Dict[str, Dict[str, dict]],
    llm_backend,
    config: dict,
    budget_max: int,
    reward_type: str,
    update: bool,
) -> dict:
    """Run one sample through the selector using pre-rendered prompts."""

    arm_costs = {}
    rendered_prompts = {}
    gold_answer = None
    question = None

    for arm_name, samples_by_id in prerendered_data.items():
        sample = samples_by_id.get(sample_id)
        if sample is None:
            arm_costs[arm_name] = budget_max + 1
            continue
        arm_costs[arm_name] = sample["tokens"]
        rendered_prompts[arm_name] = sample["prompt_body"]
        if gold_answer is None:
            gold_answer = sample["gold_answer"]
            question = sample["question"]

    if not rendered_prompts or gold_answer is None:
        return None

    # Bucketize
    bucket = "default"
    if hasattr(selector, "bucketize"):
        class _Ep:
            def __init__(self, q, e):
                self.question = q
                self.evidence = e
        bucket = selector.bucketize(_Ep(question, ""))

    chosen_arm = selector.choose_arm(bucket, arm_costs)
    prompt = rendered_prompts[chosen_arm]

    llm_response = llm_backend.generate(
        prompt,
        max_new_tokens=config["llm"]["max_new_tokens"],
        temperature=config["llm"]["temperature"],
    )

    reward = compute_reward(llm_response, gold_answer, reward_type)

    if update:
        selector.update(bucket, chosen_arm, reward, arm_costs[chosen_arm])

    return {
        "sample_id": sample_id,
        "question": question,
        "gold_answer": gold_answer,
        "chosen_arm": chosen_arm,
        "bucket": bucket,
        "tokens_used": arm_costs[chosen_arm],
        "llm_response": llm_response,
        "parsed_answer": extract_answer_xml(llm_response) or llm_response.strip(),
        "reward": reward,
        "arm_costs": arm_costs,
    }


def run_experiment_for_selector(
    selector,
    selector_name: str,
    prerendered_train: Dict[str, Dict[str, dict]],
    prerendered_eval: Optional[Dict[str, Dict[str, dict]]],
    llm_backend,
    config: dict,
    results_dir: str,
):
    mode = config["experiment"]["mode"]
    budget_max = config["budget"]["max_tokens"]
    reward_type = config["reward"]["type"]
    checkpoint_every = config["experiment"]["checkpoint_every"]

    # Get sample IDs from the first policy's prerendered data
    first_policy = next(iter(prerendered_train))
    train_ids = sorted(prerendered_train[first_policy].keys())
    eval_ids = sorted(prerendered_eval[first_policy].keys()) if prerendered_eval else []

    if config["data"].get("train_samples"):
        train_ids = train_ids[: config["data"]["train_samples"]]
    if config["data"].get("eval_samples"):
        eval_ids = eval_ids[: config["data"]["eval_samples"]]

    checkpoint_path = get_checkpoint_path(results_dir, selector_name, mode)
    checkpoint = load_checkpoint(checkpoint_path)

    if checkpoint:
        print(f"  [Resuming from checkpoint: {checkpoint['current_idx']} in {checkpoint['phase']}]")
        selector = checkpoint["selector"]
        results = checkpoint["results"]
        start_idx = checkpoint["current_idx"]
        phase = checkpoint["phase"]
    else:
        results = []
        start_idx = 0
        phase = "train"

    if mode == "train_then_test":
        if phase == "train":
            print(f"\n  Phase 1: Training on {len(train_ids)} samples")
            for idx in tqdm(range(start_idx, len(train_ids)), desc="  Train", initial=start_idx):
                result = run_one_sample(
                    train_ids[idx], selector, prerendered_train, llm_backend,
                    config, budget_max, reward_type, update=True,
                )
                if result:
                    results.append(result)
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, "train")
            phase = "test"
            start_idx = 0
            save_checkpoint(checkpoint_path, selector, results, 0, "test")

        if prerendered_eval and phase == "test":
            print(f"\n  Phase 2: Testing on {len(eval_ids)} samples")
            for idx in tqdm(range(start_idx, len(eval_ids)), desc="  Test", initial=start_idx):
                result = run_one_sample(
                    eval_ids[idx], selector, prerendered_eval, llm_backend,
                    config, budget_max, reward_type, update=False,
                )
                if result:
                    results.append(result)
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, "test")
    else:
        if phase == "train":
            print(f"\n  Training on {len(train_ids)} samples")
            for idx in tqdm(range(start_idx, len(train_ids)), desc="  Train", initial=start_idx):
                result = run_one_sample(
                    train_ids[idx], selector, prerendered_train, llm_backend,
                    config, budget_max, reward_type, update=True,
                )
                if result:
                    results.append(result)
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, "train")

    # Save results
    final = {
        "selector_name": selector_name,
        "config": config,
        "results": results,
        "summary": selector.summary(),
        "timestamp": datetime.now().isoformat(),
    }
    model_clean = config["llm"]["model"].replace("/", "_").replace("-", "_").replace(".", "_")
    results_path = os.path.join(results_dir, f"results_{model_clean}_{selector_name}_{mode}.json")
    with open(results_path, "w") as f:
        json.dump(final, f, indent=2)

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n  Results saved to: {results_path}")
    return final


def print_summary(results: dict):
    summary = results["summary"]
    print(f"\n{'='*60}")
    print(f"Summary: {results['selector_name']}")
    print(f"{'='*60}")
    if "policy" in summary:
        print(f"  Policy: {summary['policy']}")
    print(f"  Episodes: {summary['n_episodes']}")
    print(f"  Avg Tokens: {summary['avg_tokens']:.1f}")
    print(f"  Avg Reward: {summary['avg_reward']:.4f}")
    if "arm_counts" in summary:
        print(f"  Arm Counts: {summary['arm_counts']}")
    if "lambda_final" in summary:
        print(f"  Lambda Final: {summary['lambda_final']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Run tool-use policy selection experiment")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    results_dir = config["output"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # Load pre-rendered data
    prerendered_dir = config["data"]["prerendered_dir"]
    print("Loading pre-rendered prompts...")
    prerendered_train = load_prerendered_data(prerendered_dir, "train")
    prerendered_eval = None
    if config["experiment"]["mode"] == "train_then_test":
        prerendered_eval = load_prerendered_data(prerendered_dir, "eval")

    arm_names = list(prerendered_train.keys())
    print(f"  Arms: {', '.join(arm_names)}")

    # Initialize LLM
    print(f"\nInitializing LLM: {config['llm']['model']}")
    llm_backend = BedrockBackend(
        model=config["llm"]["model"],
        region_name=config["llm"].get("region_name", "us-east-1"),
    )

    # Run selectors
    all_results = []
    for selector_cfg in config["selectors"]:
        if not selector_cfg.get("enabled", True):
            continue

        selector, selector_name = initialize_selector(selector_cfg, arm_names, config["budget"])
        print(f"\n{'='*60}")
        print(f"Running: {selector_name}")
        print(f"{'='*60}")

        result = run_experiment_for_selector(
            selector, selector_name,
            prerendered_train, prerendered_eval,
            llm_backend, config, results_dir,
        )
        print_summary(result)
        all_results.append(result)

    # Combined results
    model_clean = config["llm"]["model"].replace("/", "_").replace("-", "_").replace(".", "_")
    combined_path = os.path.join(results_dir, f"combined_results_{model_clean}.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll experiments complete! Results: {combined_path}")


if __name__ == "__main__":
    main()
