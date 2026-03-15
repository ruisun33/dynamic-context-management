# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DCM (Dynamic Context Management) is a research framework for learning adaptive context window management strategies for LLMs. It uses **Primal-Dual Thompson Sampling (PD-TS)** to select among context management policies under token budget constraints. The core idea: context window management is a resource allocation problem where a bandit algorithm learns which truncation/compression policy works best per query type while respecting an average token budget.

## Repository Layout

- **`dcm/`** — Core Python package. `pip install -e .`
- **`data/`** — Datasets (2WikiMultiHop, ToolBench) and pre-rendered policy prompts
- **`experiments/`** — Experiment scripts and YAML configs per scenario

## Commands

```bash
# Install
pip install -e .

# Tests
pytest tests/ -v

# Lint
ruff check dcm/ --line-length 100
black dcm/ --check --line-length 100

# Experiments (QA)
python experiments/qa/prerender_policies.py                          # pre-render prompts
python experiments/qa/run_prerendered_experiments.py --config <yaml>  # run with pre-rendered
python experiments/qa/run_experiment.py --config <config.yaml>        # run end-to-end
```

## Architecture

### Data Flow

```
Config → Dataset (data/) → List[Episode] → ContextSegments (segments.py)
  → All policies render prompts → Compute token costs
  → PD-TS selects arm (bandits.py) → LLM generates (llm/)
  → Parse answer (answer_parsing.py) → Compute reward (rewards.py)
  → Update bandit posteriors & dual variable λ → Aggregate results
```

### Key Abstractions

**Episode** (`episode.py`): Raw dataset sample — `qid`, `question`, `answer`, `evidence`, `extra` dict.

**ContextSegments** (`segments.py`): Normalized context with typed fields — `system`, `user_query`, `history` (List[ChatTurn]), `evidence` (List[EvidenceChunk]), `tool_traces` (List[ToolCall]), `memory`. Convert via `segments_from_episode(episode, scenario)`.

**SegmentPolicy** (`policies/base.py`): Abstract class. `render(segments, budget_tokens) → str`. Organized by scenario:
- **Base (A0-A4)**: front truncate, recency, section allocation, pinned facts, summarize
- **QA (Q2-Q5)**: evidence ranking, entity pinning, hybrid, summarization
- **Tool (T3-T6)**: schema pinning, last-N outputs, trace compression, state ledger
- **Chat (C2-C5)**: persona recency, periodic summarization, topic threads, constraint ledger

Discovered via `get_policies_for_scenario("qa"|"tool"|"chat")` from `policies/registry.py`.

**PrimalDualTS** (`bandits.py`): Core algorithm. Per-(bucket, arm) Beta posteriors. Arm score: `μ_sampled - λ * (cost - target) / budget_max`. Updates posteriors (primal) and λ via gradient ascent (dual) after each episode. Buckets by evidence size × query length.

**RewardFunction** (`rewards.py`): EM, F1, LLM-judge, or hybrid cascade. Answer extraction (`answer_parsing.py`) tries XML tags → JSON → heuristic.

**LLMBackend** (`llm/base.py`): `generate(prompt) → str`. Implementations: bedrock, dummy.

**Datasets**: Presets in `data/registry.py` — `2wikimultihopqa`, `hotpotqa`, `toolbench_i1/i2/i3`, etc. Factory: `get_dataset(name, split, n_samples)`.

## Conventions

- Line length: 100 (ruff + black)
- Python ≥3.10
- Token counting in `tokenizer.py` defaults to whitespace splitting, optional tiktoken
- Prompts use section markers (`[SYSTEM]`, `[EVIDENCE]`, `[QUESTION]`, etc.) parsed by `llm/utils.py`
