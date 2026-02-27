#!/usr/bin/env python
"""
Large-scale QA policy selection experiment runner.

Supports:
- Train-then-test mode (warm-up on train, evaluate on test)
- Train-only mode
- Multiple policy selection methods (fixed, random, Thompson Sampling)
- Checkpointing and resuming
- Progress tracking with tqdm
"""

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dcm.answer_parsing import extract_answer_xml
from dcm.bandits import FixedPolicyBaseline, PDTSConfig, PrimalDualTS, RandomPolicyBaseline
from dcm.llm import get_backend
from dcm.llm.utils import parse_prompt_sections
from dcm.metrics import exact_match, f1_score
from dcm.policies.qa import (
    Q0_RawPrompt,
    Q2_FixedTopKEvidence,
    Q3_EntityPinning,
    Q4_HybridPinRecency,
    Q5_EvidenceSummarization,
)
from dcm.segments import ContextSegments, EvidenceChunk
from dcm.tokenizer import count_tokens


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_dataset(path: str, n_samples: Optional[int] = None) -> List[dict]:
    """Load dataset from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)

    if n_samples is not None:
        data = data[:n_samples]

    return data


def load_prerendered_data(prerendered_dir: str, split: str) -> Dict[str, Dict[str, dict]]:
    """
    Load pre-rendered prompts for all policies.

    Args:
        prerendered_dir: Base directory containing train/ and dev/ subdirectories
        split: 'train' or 'test' (maps to 'dev' folder)

    Returns:
        Dict[policy_name][sample_id] = {prompt_body, tokens, question, gold_answer}
    """
    # Map 'test' to 'dev' folder name
    folder_name = 'dev' if split == 'test' else split
    split_dir = os.path.join(prerendered_dir, folder_name)

    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"Pre-rendered directory not found: {split_dir}")

    prerendered = {}
    policy_files = {
        'Q0_RawPrompt': 'Q0_RawPrompt.json',
        'Q2_FixedTopKEvidence': 'Q2_FixedTopKEvidence.json',
        'Q3_EntityPinning': 'Q3_EntityPinning.json',
        'Q5_EvidenceSummarization': 'Q5_EvidenceSummarization.json',
    }

    for policy_name, filename in policy_files.items():
        filepath = os.path.join(split_dir, filename)
        if not os.path.exists(filepath):
            print(f"Warning: Pre-rendered file not found: {filepath}")
            continue

        with open(filepath) as f:
            data = json.load(f)

        # Index by sample ID
        prerendered[policy_name] = {sample['_id']: sample for sample in data}
        print(f"Loaded {len(data)} pre-rendered prompts for {policy_name} ({split})")

    return prerendered


def create_segments_from_dataset(example: dict) -> Tuple[ContextSegments, str]:
    """Convert dataset example to ContextSegments."""
    question = example['question']
    answer = example['answer']

    # Build evidence chunks
    evidence_chunks = []
    for ctx in example['context']:
        title = ctx[0]
        sentences = ctx[1]
        text = ' '.join(sentences)
        evidence_chunks.append(
            EvidenceChunk(text=text, source=title)
        )

    # Build segments
    segments = ContextSegments(
        system="You are an expert question answering system. Answer questions based on the provided evidence.\n\nIMPORTANT: Provide ONLY the direct answer in 1-5 words. Do NOT include explanations, reasoning, or additional context. Extract only the specific answer requested.\n\nProvide your answer in <answer></answer> XML tags. For example: <answer>Paris</answer>",
        user_query=question,
        evidence=evidence_chunks,
    )

    return segments, answer


def initialize_policies(config: dict, llm_backend) -> Dict[str, any]:
    """Initialize all enabled policies."""
    policies = {}

    for policy_cfg in config['policies']:
        if not policy_cfg['enabled']:
            continue

        name = policy_cfg['name']
        hyperparams = policy_cfg.get('hyperparams', {})

        if name == "Q0_RawPrompt":
            policies[name] = Q0_RawPrompt()
        elif name == "Q2_FixedTopKEvidence":
            policies[name] = Q2_FixedTopKEvidence(**hyperparams)
        elif name == "Q3_EntityPinning":
            policies[name] = Q3_EntityPinning(**hyperparams, llm_backend=llm_backend)
        elif name == "Q4_HybridPinRecency":
            policies[name] = Q4_HybridPinRecency(**hyperparams, llm_backend=llm_backend)
        elif name == "Q5_EvidenceSummarization":
            policies[name] = Q5_EvidenceSummarization(**hyperparams, llm_backend=llm_backend)
        else:
            raise ValueError(f"Unknown policy: {name}")

    return policies


def initialize_selector(selector_cfg: dict, arm_names: List[str], budget_config: dict):
    """Initialize a policy selector based on configuration."""
    selector_type = selector_cfg['type']

    if selector_type == 'fixed':
        policy_name = selector_cfg['fixed_policy']
        return FixedPolicyBaseline(policy_name), f"fixed_{policy_name}"

    elif selector_type == 'random':
        seed = selector_cfg.get('seed', 0)
        return RandomPolicyBaseline(
            arms=arm_names,
            budget_max=budget_config['max_tokens'],
            seed=seed
        ), "random"

    elif selector_type == 'thompson_sampling':
        ts_config = selector_cfg['config']
        pdts_cfg = PDTSConfig(
            budget_max=budget_config['max_tokens'],
            budget_target=budget_config['target_tokens'],
            dual_lr=ts_config.get('dual_lr', 0.001),
            success_threshold=ts_config.get('success_threshold', 0.5),
            normalize_cost=ts_config.get('normalize_cost', True),
            lambda_init=ts_config.get('lambda_init', 0.0),
            lambda_max=ts_config.get('lambda_max', 10.0),
            seed=ts_config.get('seed', 0),
        )
        return PrimalDualTS(arms=arm_names, cfg=pdts_cfg), "thompson_sampling"

    else:
        raise ValueError(f"Unknown selector type: {selector_type}")


def render_prompt_with_policy(segments: ContextSegments, policy, budget_tokens: int) -> str:
    """Render prompt using a policy."""
    rendered = policy.render(segments, budget_tokens)
    return rendered


def build_prompt_rendering_info(
    policy_name: str,
    prompt_body: str,
    tokens: int,
    config: dict,
    llm_backend=None
) -> dict:
    """
    Build prompt rendering information with parsed sections and formatted prompt.

    Args:
        policy_name: Name of the policy used
        prompt_body: The raw prompt string
        tokens: Token count for the prompt
        config: Experiment configuration
        llm_backend: Optional LLM backend for formatting (vLLM chat template)

    Returns:
        Dict with prompt_body, tokens, parsed_sections, and api_body/formatted_prompt
    """
    # Parse the prompt to show how it's structured
    system_content, history_messages, user_content = parse_prompt_sections(prompt_body)

    # Build messages array
    messages = list(history_messages)
    if system_content:
        messages.insert(0, {"role": "system", "content": system_content})
    messages.append({"role": "user", "content": user_content})

    result = {
        'policy': policy_name,
        'prompt_body': prompt_body,
        'tokens': tokens,
        'parsed_sections': {
            'system_content': system_content,
            'history_messages': history_messages,
            'user_content': user_content
        },
    }

    # Format based on backend type
    backend_type = config['llm'].get('backend', 'bedrock')

    if backend_type == 'vllm' and llm_backend is not None:
        # For vLLM: apply chat template to get formatted prompt
        try:
            from dcm.llm.vllm import VLLMBackend
            if isinstance(llm_backend, VLLMBackend) and llm_backend.tokenizer is not None:
                formatted_prompt = llm_backend.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
                result['formatted_prompt'] = formatted_prompt
                result['messages'] = messages
            else:
                # Fallback if tokenizer not available
                result['raw_prompt'] = prompt_body
                result['messages'] = messages
        except Exception as e:
            print(f"Warning: Could not format prompt with chat template: {e}")
            result['raw_prompt'] = prompt_body
            result['messages'] = messages
    else:
        # For Bedrock: show API body structure
        bedrock_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": config['llm']['max_new_tokens'],
            "temperature": config['llm']['temperature'],
            "messages": [m for m in messages if m['role'] != 'system'],
        }
        if system_content:
            bedrock_body["system"] = system_content
        result['bedrock_api_body'] = bedrock_body

    return result


def run_llm(llm_backend, prompt: str, config: dict) -> str:
    """Run LLM on prompt."""
    response = llm_backend.generate(
        prompt,
        max_new_tokens=config['llm']['max_new_tokens'],
        temperature=config['llm']['temperature']
    )
    return response


def compute_reward(prediction: str, gold_answer: str, reward_type: str) -> float:
    """Compute reward for prediction."""
    # Parse XML answer
    parsed = extract_answer_xml(prediction)
    if not parsed:
        parsed = prediction.strip()

    if reward_type == 'em' or reward_type == 'exact_match':
        return exact_match(parsed, gold_answer)
    elif reward_type == 'f1' or reward_type == 'f1_score':
        return f1_score(parsed, gold_answer)
    elif reward_type == 'hybrid':
        # Use max of EM and F1
        return max(exact_match(parsed, gold_answer), f1_score(parsed, gold_answer))
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")


def get_checkpoint_path(results_dir: str, selector_name: str, mode: str) -> str:
    """Get checkpoint file path."""
    return os.path.join(results_dir, f"checkpoint_{selector_name}_{mode}.pkl")


def save_checkpoint(
    checkpoint_path: str,
    selector,
    results: List[dict],
    current_idx: int,
    phase: str
):
    """Save checkpoint."""
    checkpoint = {
        'selector': selector,
        'results': results,
        'current_idx': current_idx,
        'phase': phase,
    }

    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(checkpoint_path: str) -> Optional[dict]:
    """Load checkpoint if exists."""
    if not os.path.exists(checkpoint_path):
        return None

    with open(checkpoint_path, 'rb') as f:
        return pickle.load(f)


def run_experiment_for_selector(
    selector,
    selector_name: str,
    policies: Dict[str, any],
    train_data: List[dict],
    test_data: Optional[List[dict]],
    llm_backend,
    config: dict,
    results_dir: str,
):
    """Run experiment for a single policy selector."""
    mode = config['experiment']['mode']
    budget_max = config['budget']['max_tokens']
    reward_type = config['reward']['type']
    checkpoint_every = config['experiment']['checkpoint_every']

    # Load pre-rendered data if configured
    prerendered_train = None
    prerendered_test = None
    if config.get('data', {}).get('use_prerendered', False):
        prerendered_dir = config['data'].get('prerendered_dir')
        if prerendered_dir:
            print(f"\n  Loading pre-rendered prompts from: {prerendered_dir}")
            try:
                prerendered_train = load_prerendered_data(prerendered_dir, 'train')
                if test_data:
                    prerendered_test = load_prerendered_data(prerendered_dir, 'test')
                print(f"  ✓ Pre-rendered data loaded successfully")
            except Exception as e:
                print(f"  Warning: Could not load pre-rendered data: {e}")
                print(f"  Falling back to on-the-fly rendering")

    # Check for existing checkpoint
    checkpoint_path = get_checkpoint_path(results_dir, selector_name, mode)
    checkpoint = load_checkpoint(checkpoint_path)

    if checkpoint:
        print(f"  [Resuming from checkpoint: {checkpoint['current_idx']} samples in {checkpoint['phase']} phase]")
        selector = checkpoint['selector']
        results = checkpoint['results']
        start_idx = checkpoint['current_idx']
        phase = checkpoint['phase']
    else:
        print(f"  [Starting fresh experiment]")
        results = []
        start_idx = 0
        phase = 'train'

    # Phase 1: Training (with updates)
    if mode == "train_then_test":
        if phase == 'train':
            print(f"\n  Phase 1: Training on {len(train_data)} samples (updating selector)")
            for idx in tqdm(range(start_idx, len(train_data)), desc="  Train", initial=start_idx):
                sample = train_data[idx]
                result = run_one_sample(
                    sample, selector, policies, llm_backend, config, budget_max, reward_type, update=True,
                    prerendered_data=prerendered_train
                )
                results.append(result)

                # Checkpoint
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, 'train')

            # Update phase
            phase = 'test'
            start_idx = 0
            save_checkpoint(checkpoint_path, selector, results, 0, 'test')

        # Phase 2: Testing (no updates)
        if test_data and phase == 'test':
            print(f"\n  Phase 2: Testing on {len(test_data)} samples (no updates)")
            for idx in tqdm(range(start_idx, len(test_data)), desc="  Test", initial=start_idx):
                sample = test_data[idx]
                result = run_one_sample(
                    sample, selector, policies, llm_backend, config, budget_max, reward_type, update=False,
                    prerendered_data=prerendered_test
                )
                results.append(result)

                # Checkpoint
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, 'test')

    else:  # train_only mode
        if phase == 'train':
            print(f"\n  Training on {len(train_data)} samples (updating selector)")
            for idx in tqdm(range(start_idx, len(train_data)), desc="  Train", initial=start_idx):
                sample = train_data[idx]
                result = run_one_sample(
                    sample, selector, policies, llm_backend, config, budget_max, reward_type, update=True,
                    prerendered_data=prerendered_train
                )
                results.append(result)

                # Checkpoint
                if (idx + 1) % checkpoint_every == 0:
                    save_checkpoint(checkpoint_path, selector, results, idx + 1, 'train')

    # Save final results
    final_results = {
        'selector_name': selector_name,
        'config': config,
        'results': results,
        'summary': selector.summary(),
        'timestamp': datetime.now().isoformat(),
    }

    # Include model name in filename for clarity
    model_name = config['llm'].get('model', 'unknown')
    # Clean model name for filename (remove special chars)
    model_name_clean = model_name.replace('/', '_').replace('-', '_').replace('.', '_')
    results_path = os.path.join(results_dir, f"results_{model_name_clean}_{selector_name}_{mode}.json")
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)

    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    print(f"\n  ✓ Results saved to: {results_path}")
    return final_results


def run_one_sample(
    sample: dict,
    selector,
    policies: Dict[str, any],
    llm_backend,
    config: dict,
    budget_max: int,
    reward_type: str,
    update: bool,
    prerendered_data: Optional[Dict[str, Dict[str, dict]]] = None
) -> dict:
    """Run one sample through the selector."""
    # Create segments
    segments, gold_answer = create_segments_from_dataset(sample)
    sample_id = sample.get('_id')

    # Get arm costs (render all policies to get token counts)
    arm_costs = {}
    rendered_prompts = {}

    # Check if we should use pre-rendered data
    use_prerendered = prerendered_data is not None and sample_id is not None

    for arm_name, policy in policies.items():
        try:
            if use_prerendered and arm_name in prerendered_data:
                # Use pre-rendered prompt
                prerendered_sample = prerendered_data[arm_name].get(sample_id)
                if prerendered_sample:
                    prompt = prerendered_sample['prompt_body']
                    tokens = prerendered_sample['tokens']
                    arm_costs[arm_name] = tokens
                    rendered_prompts[arm_name] = prompt
                else:
                    # Fallback to rendering if sample not found in pre-rendered data
                    print(f"Warning: Sample {sample_id} not found in pre-rendered {arm_name}, rendering on-the-fly")
                    prompt = render_prompt_with_policy(segments, policy, budget_max)
                    tokens = count_tokens(prompt)
                    arm_costs[arm_name] = tokens
                    rendered_prompts[arm_name] = prompt
            else:
                # Render on-the-fly
                prompt = render_prompt_with_policy(segments, policy, budget_max)
                tokens = count_tokens(prompt)
                arm_costs[arm_name] = tokens
                rendered_prompts[arm_name] = prompt
        except Exception as e:
            print(f"Warning: Failed to render {arm_name}: {e}")
            arm_costs[arm_name] = budget_max + 1  # Make infeasible

    # Bucketize (for TS)
    if hasattr(selector, 'bucketize'):
        # Create a simple episode-like object for bucketizing
        class SimpleEpisode:
            def __init__(self, question, evidence):
                self.question = question
                self.evidence = '\n'.join([e.to_string() for e in evidence])

        episode = SimpleEpisode(segments.user_query, segments.evidence)
        bucket = selector.bucketize(episode)
    else:
        bucket = "default"

    # Choose arm
    chosen_arm = selector.choose_arm(bucket, arm_costs)

    # Generate response
    prompt = rendered_prompts[chosen_arm]
    llm_response = run_llm(llm_backend, prompt, config)

    # Compute reward
    reward = compute_reward(llm_response, gold_answer, reward_type)

    # Update selector (if in training phase)
    if update:
        selector.update(bucket, chosen_arm, reward, arm_costs[chosen_arm])

    # Determine if we should save rendered prompts
    save_prompts = config.get('output', {}).get('save_rendered_prompts', False)

    # Build detailed segments breakdown
    segments_breakdown = {
        'system': {
            'content': segments.system,
            'tokens': count_tokens(segments.system) if segments.system else 0
        },
        'user_query': {
            'content': segments.user_query,
            'tokens': count_tokens(segments.user_query)
        },
        'evidence': [
            {
                'index': i,
                'text': chunk.text,
                'source': chunk.source,
                'tokens': count_tokens(chunk.to_string())
            }
            for i, chunk in enumerate(segments.evidence, 1)
        ],
        'evidence_summary': {
            'num_chunks': len(segments.evidence),
            'total_tokens': sum(count_tokens(chunk.to_string()) for chunk in segments.evidence)
        }
    }

    # Build prompt rendering information for chosen arm
    prompt_rendering = build_prompt_rendering_info(
        policy_name=chosen_arm,
        prompt_body=rendered_prompts[chosen_arm],
        tokens=arm_costs[chosen_arm],
        config=config,
        llm_backend=llm_backend
    )

    # Return result
    result = {
        'question': segments.user_query,
        'gold_answer': gold_answer,
        'chosen_arm': chosen_arm,
        'bucket': bucket,
        'tokens_used': arm_costs[chosen_arm],
        'llm_response': llm_response,
        'parsed_answer': extract_answer_xml(llm_response) or llm_response.strip(),
        'reward': reward,
        'arm_costs': arm_costs,
        'segments_breakdown': segments_breakdown,  # Original segments before policy rendering
        'prompt_rendering': prompt_rendering,  # Final prompt sent to LLM
    }

    # Optionally include all rendered prompts (for all arms)
    if save_prompts:
        result['all_rendered_prompts'] = {
            arm_name: build_prompt_rendering_info(
                policy_name=arm_name,
                prompt_body=prompt,
                tokens=arm_costs[arm_name],
                config=config,
                llm_backend=llm_backend
            )
            for arm_name, prompt in rendered_prompts.items()
        }

    return result


def print_summary(results: dict):
    """Print experiment summary."""
    summary = results['summary']

    print("\n" + "="*80)
    print(f"Experiment Summary: {results['selector_name']}")
    print("="*80)

    if 'policy' in summary:
        print(f"  Policy: {summary['policy']}")

    print(f"  Episodes: {summary['n_episodes']}")
    print(f"  Avg Tokens: {summary['avg_tokens']:.1f}")
    print(f"  Avg Reward: {summary['avg_reward']:.4f}")

    if 'arm_counts' in summary:
        print(f"\n  Arm Selection Counts:")
        for arm, count in summary['arm_counts'].items():
            print(f"    {arm}: {count}")

    if 'arm_stats' in summary:
        print(f"\n  Arm Statistics:")
        for arm, stats in summary['arm_stats'].items():
            print(f"    {arm}:")
            print(f"      Count: {stats['count']}")
            print(f"      Empirical Mean: {stats['empirical_mean']:.4f}")

    if 'lambda_final' in summary:
        print(f"\n  Thompson Sampling Stats:")
        print(f"    Final Lambda: {summary['lambda_final']:.4f}")
        print(f"    Mean Lambda: {summary['lambda_mean']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Run QA policy selection experiment")
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/qa/config.yaml',
        help='Path to config YAML file'
    )
    args = parser.parse_args()

    # Load config
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)

    # Create results directory
    results_dir = config['output']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    # Load datasets
    print(f"\nLoading datasets...")
    train_data = load_dataset(
        config['data']['train_path'],
        config['data']['train_samples']
    )
    print(f"  Train: {len(train_data)} samples")

    test_data = None
    if config['experiment']['mode'] == 'train_then_test':
        test_data = load_dataset(
            config['data']['test_path'],
            config['data']['test_samples']
        )
        print(f"  Test: {len(test_data)} samples")

    # Initialize LLM backend
    print(f"\nInitializing LLM backend: {config['llm']['backend']} ({config['llm']['model']})")
    llm_backend = get_backend(
        name=config['llm']['backend'],
        model=config['llm']['model'],
        region_name=config['llm'].get('region_name', 'us-east-1')
    )

    # Initialize policies
    print(f"\nInitializing policies...")
    policies = initialize_policies(config, llm_backend)
    arm_names = list(policies.keys())
    print(f"  Enabled policies: {', '.join(arm_names)}")

    # Run experiments for each selector
    print(f"\n{'='*80}")
    print("Running Experiments")
    print(f"{'='*80}")

    all_results = []

    for selector_cfg in config['selectors']:
        if not selector_cfg['enabled']:
            continue

        print(f"\n{'='*80}")
        selector, selector_name = initialize_selector(
            selector_cfg, arm_names, config['budget']
        )
        print(f"Running: {selector_name}")
        print(f"{'='*80}")

        results = run_experiment_for_selector(
            selector=selector,
            selector_name=selector_name,
            policies=policies,
            train_data=train_data,
            test_data=test_data,
            llm_backend=llm_backend,
            config=config,
            results_dir=results_dir,
        )

        print_summary(results)
        all_results.append(results)

    # Save combined results with model name
    model_name = config['llm'].get('model', 'unknown')
    model_name_clean = model_name.replace('/', '_').replace('-', '_').replace('.', '_')
    combined_path = os.path.join(results_dir, f"combined_results_{model_name_clean}.json")
    with open(combined_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"All experiments complete!")
    print(f"Combined results saved to: {combined_path}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
