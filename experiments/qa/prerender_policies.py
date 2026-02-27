"""
Pre-render policy prompts for QA experiments - One file per policy.

This script renders each policy separately and stores results in individual files.
Benefits:
- One file per policy (easy to extend with new policies)
- Iterative writing with checkpoint support
- Resume interrupted rendering
- Track sample IDs for debugging
- Enable LLM processing without speed penalty during experiments
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

from dcm.llm.bedrock import BedrockBackend
from dcm.llm.vllm import VLLMBackend
from dcm.policies.qa import (
    Q0_RawPrompt,
    Q2_FixedTopKEvidence,
    Q3_EntityPinning,
    Q5_EvidenceSummarization,
)
from dcm.segments import EvidenceChunk, ContextSegments
from dcm.tokenizer import count_tokens


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    import yaml
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_qa_sample(sample: dict, config: dict) -> tuple:
    """
    Load a QA sample and build context segments.

    Returns:
        (segments, gold_answer, sample_id)
    """
    question = sample['question']
    answer = sample['answer']
    context = sample['context']
    sample_id = sample.get('_id', None)

    # Build evidence chunks
    evidence_chunks = []
    for ctx in context:
        title = ctx[0]
        sentences = ctx[1]
        text = ' '.join(sentences)
        evidence_chunks.append(
            EvidenceChunk(text=text, source=title)
        )

    # Build segments with improved system prompt
    segments = ContextSegments(
        system="You are an expert question answering system. Answer questions based on the provided evidence.\n\nIMPORTANT: Provide ONLY the direct answer in 1-5 words. Do NOT include explanations, reasoning, or additional context. Extract only the specific answer requested.\n\nProvide your answer in <answer></answer> XML tags. For example: <answer>Paris</answer>",
        user_query=question,
        evidence=evidence_chunks,
    )

    return segments, answer, sample_id


def initialize_policy(policy_name: str, config: dict, llm_backend=None):
    """Initialize a specific policy."""
    # Find policy config
    policy_cfg = None
    for cfg in config['policies']:
        if cfg['name'] == policy_name:
            policy_cfg = cfg
            break

    if not policy_cfg:
        raise ValueError(f"Policy {policy_name} not found in config")

    hyperparams = policy_cfg.get('hyperparams', {})

    if policy_name == 'Q0_RawPrompt':
        return Q0_RawPrompt()
    elif policy_name == 'Q2_FixedTopKEvidence':
        return Q2_FixedTopKEvidence(**hyperparams)
    elif policy_name == 'Q3_EntityPinning':
        return Q3_EntityPinning(**hyperparams, llm_backend=llm_backend)
    elif policy_name == 'Q5_EvidenceSummarization':
        return Q5_EvidenceSummarization(**hyperparams, llm_backend=llm_backend)
    else:
        raise ValueError(f"Unknown policy: {policy_name}")


def initialize_llm_backend(config: dict):
    """Initialize LLM backend for policy preprocessing."""
    llm_config = config['llm']
    backend_type = llm_config.get('backend', 'bedrock')

    if backend_type == 'bedrock':
        return BedrockBackend(
            model=llm_config['model'],
            region_name=llm_config.get('region_name', 'us-east-1'),
            max_new_tokens=llm_config.get('max_new_tokens', 200),
            temperature=llm_config.get('temperature', 0.0),
        )
    elif backend_type == 'vllm':
        return VLLMBackend(
            model_name=llm_config['model'],
            tensor_parallel_size=llm_config.get('tensor_parallel_size', 1),
            gpu_memory_utilization=llm_config.get('gpu_memory_utilization', 0.9),
            trust_remote_code=llm_config.get('trust_remote_code', True),
            max_new_tokens=llm_config.get('max_new_tokens', 200),
            temperature=llm_config.get('temperature', 0.0),
        )
    else:
        raise ValueError(f"Unknown backend: {backend_type}")


def load_checkpoint(output_file: str) -> tuple:
    """
    Load existing checkpoint file to resume rendering.

    Returns:
        (processed_ids, prerendered_samples)
    """
    if not os.path.exists(output_file):
        return set(), []

    with open(output_file, 'r') as f:
        prerendered = json.load(f)

    processed_ids = {s['_id'] for s in prerendered if '_id' in s}
    return processed_ids, prerendered


def save_checkpoint(output_file: str, prerendered: List[dict]):
    """Save checkpoint (overwrite file with all samples)."""
    with open(output_file, 'w') as f:
        json.dump(prerendered, f, indent=2)


def process_single_sample(sample: dict, policy_name: str, config: dict, llm_backend=None) -> dict:
    """
    Process a single sample (for multiprocessing).

    Returns a dict with rendering result or error.
    Note: Policy is initialized inside worker to avoid pickling issues.
    """
    sample_id = sample.get('_id')

    try:
        # Initialize LLM backend inside worker if needed (for thread safety)
        if llm_backend is None:
            llm_backend = initialize_llm_backend(config)

        # Initialize policy inside worker (to avoid pickling issues)
        policy = initialize_policy(policy_name, config, llm_backend)

        # Load and render
        segments, answer, _ = load_qa_sample(sample, config)

        # Render with max budget
        budget_max = config['budget']['max_tokens']
        prompt_body = policy.render(segments, budget_max)
        tokens = count_tokens(prompt_body)

        return {
            '_id': sample_id,
            'question': sample['question'],
            'gold_answer': answer,
            'type': sample.get('type'),
            'prompt_body': prompt_body,
            'tokens': tokens,
            'success': True,
        }
    except Exception as e:
        return {
            '_id': sample_id,
            'question': sample.get('question'),
            'gold_answer': None,
            'error': str(e),
            'success': False,
        }


def prerender_policy(
    policy_name: str,
    samples: List[dict],
    config: dict,
    output_file: str,
    llm_backend=None,
    resume: bool = True,
    num_workers: int = 1
):
    """
    Pre-render a single policy for all samples with checkpointing.

    Saves results iteratively to support resuming interrupted runs.
    Supports multiprocessing for faster rendering.
    """
    # Load checkpoint if resuming
    processed_ids, prerendered = load_checkpoint(output_file) if resume else (set(), [])

    if processed_ids:
        print(f"  Resuming: {len(processed_ids)} samples already processed")

    # Filter out already processed samples
    remaining_samples = [s for s in samples if s.get('_id') not in processed_ids]

    if not remaining_samples:
        print(f"  All samples already processed!")
        return prerendered

    print(f"  Processing {len(remaining_samples)} samples with {num_workers} worker(s)...")

    # Track statistics
    errors = 0

    if num_workers == 1:
        # Single-threaded processing
        for sample in tqdm(remaining_samples, desc=f"  {policy_name}"):
            result = process_single_sample(sample, policy_name, config, llm_backend)

            if result['success']:
                del result['success']
                prerendered.append(result)
            else:
                errors += 1
                prerendered.append({
                    '_id': result['_id'],
                    'question': result.get('question'),
                    'gold_answer': None,
                    'error': result.get('error'),
                })

            # Save checkpoint every 10 samples
            if len(prerendered) % 10 == 0:
                save_checkpoint(output_file, prerendered)
    else:
        # Multi-threaded processing with submit/as_completed for better incremental progress
        # Each worker will initialize its own LLM backend
        process_fn = partial(process_single_sample, policy_name=policy_name, config=config, llm_backend=None)

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            futures = {executor.submit(process_fn, sample): sample for sample in remaining_samples}

            # Process results as they complete
            for future in tqdm(as_completed(futures), total=len(remaining_samples), desc=f"  {policy_name}"):
                result = future.result()

                if result['success']:
                    del result['success']
                    prerendered.append(result)
                else:
                    errors += 1
                    prerendered.append({
                        '_id': result['_id'],
                        'question': result.get('question'),
                        'gold_answer': None,
                        'error': result.get('error'),
                    })

                # Save checkpoint every 10 samples (incremental)
                if len(prerendered) % 10 == 0:
                    save_checkpoint(output_file, prerendered)

    # Final save
    save_checkpoint(output_file, prerendered)

    # Print statistics
    valid_samples = [s for s in prerendered if 'tokens' in s]
    if valid_samples:
        avg_tokens = sum(s['tokens'] for s in valid_samples) / len(valid_samples)
        print(f"    ✓ {len(valid_samples)} samples, avg {avg_tokens:.1f} tokens")
    if errors > 0:
        print(f"    ⚠ {errors} errors")

    return prerendered


def main():
    parser = argparse.ArgumentParser(description="Pre-render QA policy prompts (one file per policy)")
    parser.add_argument(
        '--config',
        type=str,
        default='experiments/qa/config_prerender_with_llm.yaml',
        help='Path to experiment config YAML'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/2wikimultihop/prerendered',
        help='Base output directory (will create train/ and dev/ subdirectories)'
    )
    parser.add_argument(
        '--split',
        type=str,
        choices=['train', 'test', 'both'],
        default='both',
        help='Which split to pre-render'
    )
    parser.add_argument(
        '--policy',
        type=str,
        default=None,
        help='Render only specific policy (default: all enabled policies)'
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of samples (for testing)'
    )
    parser.add_argument(
        '--no-resume',
        action='store_true',
        help='Start fresh (ignore existing checkpoint files)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Number of parallel workers (default: 1). Use 0 for auto (CPU count)'
    )
    args = parser.parse_args()

    # Auto-detect worker count if workers=0 (default to 8 for I/O bound tasks)
    if args.workers == 0:
        args.workers = min(8, os.cpu_count() or 1)
        print(f"Auto-detected {args.workers} workers")

    # Load config
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)

    # Create output directories (separate folders for train and dev)
    train_output_dir = os.path.join(args.output_dir, 'train')
    dev_output_dir = os.path.join(args.output_dir, 'dev')
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(dev_output_dir, exist_ok=True)

    # Initialize LLM backend
    print("\nInitializing LLM backend...")
    llm_backend = initialize_llm_backend(config)

    # Get enabled policies
    if args.policy:
        policy_names = [args.policy]
    else:
        policy_names = [p['name'] for p in config['policies'] if p.get('enabled', True)]

    print(f"\nPolicies to render: {', '.join(policy_names)}")

    # Check LLM processing
    for policy_cfg in config['policies']:
        if policy_cfg['name'] in policy_names:
            hyperparams = policy_cfg.get('hyperparams', {})
            if hyperparams.get('use_llm_extraction') or hyperparams.get('use_llm_summarization'):
                print(f"  ⚡ {policy_cfg['name']}: LLM processing enabled")

    # Process train split
    if args.split in ['train', 'both']:
        print("\n" + "="*80)
        print("Pre-rendering TRAIN split")
        print("="*80)

        train_path = config['data']['train_path']
        with open(train_path) as f:
            train_data = json.load(f)

        train_samples = config['data'].get('train_samples', len(train_data))
        if args.limit:
            train_samples = min(train_samples, args.limit)

        train_data = train_data[:train_samples]
        print(f"\nProcessing {len(train_data)} training samples...")

        for policy_name in policy_names:
            print(f"\nPolicy: {policy_name}")

            # Output file: {policy_name}.json in train/ directory
            output_file = os.path.join(train_output_dir, f'{policy_name}.json')

            # Render with checkpointing
            prerender_policy(
                policy_name,
                train_data,
                config,
                output_file,
                llm_backend=llm_backend,
                resume=not args.no_resume,
                num_workers=args.workers
            )

    # Process test split
    if args.split in ['test', 'both']:
        print("\n" + "="*80)
        print("Pre-rendering TEST split")
        print("="*80)

        test_path = config['data']['test_path']
        with open(test_path) as f:
            test_data = json.load(f)

        test_samples = config['data'].get('test_samples', len(test_data))
        if args.limit:
            test_samples = min(test_samples, args.limit)

        test_data = test_data[:test_samples]
        print(f"\nProcessing {len(test_data)} test samples...")

        for policy_name in policy_names:
            print(f"\nPolicy: {policy_name}")

            # Output file: {policy_name}.json in dev/ directory
            output_file = os.path.join(dev_output_dir, f'{policy_name}.json')

            # Render with checkpointing
            prerender_policy(
                policy_name,
                test_data,
                config,
                output_file,
                llm_backend=llm_backend,
                resume=not args.no_resume,
                num_workers=args.workers
            )

    print("\n" + "="*80)
    print("Pre-rendering complete!")
    print("="*80)
    print(f"\nOutput directory: {args.output_dir}")
    print("\nFiles created:")
    for policy_name in policy_names:
        if args.split in ['train', 'both']:
            print(f"  - train/{policy_name}.json")
        if args.split in ['test', 'both']:
            print(f"  - dev/{policy_name}.json")


if __name__ == '__main__':
    main()
