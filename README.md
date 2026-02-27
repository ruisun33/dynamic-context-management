# DCM: Dynamic Context Management for LLMs

**Learning context window management via Primal-Dual Thompson Sampling.**

DCM treats LLM context window management as a constrained bandit problem.
Multiple *policies* (arms) each render a prompt differently — truncate from
the front, pin key entities, summarize older evidence, etc. — and a
Primal-Dual Thompson Sampling algorithm learns which policy to use per
question while respecting an average token budget constraint.

## Key idea

| Component | Role |
|-----------|------|
| **Policies (arms)** | Different strategies for fitting context into a token budget |
| **Thompson Sampling** | Learns which policy works best per question type |
| **Lagrangian dual** | Enforces an *average* token budget across episodes |

## Context segments

Every prompt is assembled from a subset of these segments:

| Segment | Description |
|---------|-------------|
| **S** — System | Instructions (always pinned) |
| **U** — User query | Current question (always pinned) |
| **H** — History | Prior conversation turns |
| **E** — Evidence | Retrieved documents / passages |
| **T** — Tool traces | Tool calls, outputs, schemas |
| **M** — Memory | Extracted facts, constraints |

## Policies

### Base (all scenarios)

| Policy | Strategy |
|--------|----------|
| A0 | Front-truncate |
| A1 | Recency (keep last K tokens) |
| A2 | Fixed section allocation |
| A3 | Pin extracted facts + recency fill |
| A4 | Summarize-then-pack |

### QA scenario

| Policy | Strategy |
|--------|----------|
| Q0 | Raw prompt (no policy) |
| Q2 | Top-K evidence by relevance score |
| Q3 | Entity pinning (line-level, multi-hop aware) |
| Q4 | Hybrid pin + recency (passage-level) |
| Q5 | Evidence summarization |
| Q7 | Dedup + anti-distractor |

### Tool scenario

| Policy | Strategy |
|--------|----------|
| T3 | Pin schemas for used tools + recent outputs |
| T4 | Last-N tool outputs with minimal schemas |
| T5 | Compress older traces, keep recent verbatim |
| T6 | Structured state ledger |

## Installation

```bash
pip install -e .

# With vLLM support
pip install -e ".[vllm]"

# With AWS Bedrock support
pip install -e ".[bedrock]"

# Everything
pip install -e ".[all]"
```

## Quick start

```python
from dcm import (
    PrimalDualTS, PDTSConfig,
    get_policies_for_scenario,
    ContextSegments, EvidenceChunk,
)
from dcm.llm import get_backend

# 1. Pick an LLM backend
llm = get_backend("bedrock", model="claude-sonnet-4.5")

# 2. Get policies for the QA scenario
policies = get_policies_for_scenario("qa")

# 3. Set up the bandit
cfg = PDTSConfig(budget_max=4096, budget_target=800)
bandit = PrimalDualTS(arms=list(policies.keys()), cfg=cfg)

# 4. Per episode: choose arm → render → generate → update
arm = bandit.choose_arm(bucket="default", arm_costs={...})
prompt = policies[arm].render(segments, budget_tokens=4096)
response = llm.generate(prompt)
bandit.update(bucket="default", arm=arm, reward=score, tokens_used=n)
```

## Running experiments

The QA experiments use pre-rendered prompts for reproducibility:

```bash
# 1. Pre-render prompts for all policies
python experiments/qa/prerender_policies.py --config experiments/qa/config.yaml

# 2. Run all selector × budget combinations
python experiments/qa/run_prerendered_experiments.py \
    --selectors ts q0 q2 q3 q5 random \
    --budgets tight medium loose
```

See `experiments/qa/` for configs and analysis scripts.

## LLM backends

DCM ships with two backends:

| Backend | Use case |
|---------|----------|
| `vllm` | Local inference with open models (Llama, Mistral, etc.) |
| `bedrock` | AWS Bedrock API (Claude models) |

A `DummyBackend` is included for testing.

## Project structure

```
dcm/
├── bandits.py          # Primal-Dual Thompson Sampling
├── segments.py         # Context segment data structures
├── episode.py          # Episode (question + evidence + answer)
├── tokenizer.py        # Token counting (tiktoken / transformers / char)
├── metrics.py          # EM, F1
├── rewards.py          # Reward functions
├── answer_parsing.py   # Extract answers from LLM output
├── llm_processing.py   # LLM-based summarization & extraction
├── policies/           # Context management policies
│   ├── base.py         # A0–A4
│   ├── qa.py           # Q0, Q2–Q5, Q7
│   ├── tool.py         # T3–T6
│   ├── chat.py         # C2–C5 (stubs)
│   └── registry.py     # get_policies_for_scenario()
├── llm/                # LLM backends
│   ├── base.py         # Abstract base + DummyBackend
│   ├── vllm.py         # vLLM (local)
│   ├── bedrock.py      # AWS Bedrock (Claude)
│   └── utils.py        # Prompt section parsing
└── data/               # Dataset loaders
    ├── base.py         # HuggingFace / JSONL loaders
    ├── registry.py     # Dataset presets
    └── toolbench.py    # ToolBench loader
```
