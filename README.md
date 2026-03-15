# DCM: Dynamic Context Management for LLMs

**Learning Context Window Management via Primal-Dual Thompson Sampling**

DCM is a framework for adaptively selecting context management strategies for Large Language Models under token budget constraints.

## Key Idea

Context window management is a resource allocation problem. DCM uses:
- **Thompson Sampling** to learn which context policies work best
- **Lagrangian duality** to enforce average token budget constraints

## Context Segments

Every prompt is constructed from these segments:
- **S**: System instructions (always pinned)
- **U**: User query (always pinned)
- **H**: Chat history (prior turns)
- **E**: Evidence (retrieved docs/passages)
- **T**: Tool traces (calls + outputs + schemas)
- **M**: Memory block (extracted facts, constraints)

## Scenarios & Policies

### Base Policies (A0-A4) - Used in all scenarios

| Policy | Description |
|--------|-------------|
| **A0_front** | Keep earliest tokens up to budget |
| **A1_recency** | Keep most recent tokens + pinned segments |
| **A2_section** | Fixed allocation: 50% primary segment, 50% recency |
| **A3_facts_recency** | Pin extracted entities/facts, fill with recency |
| **A4_summarize** | Summarize older content, pack with recent (expensive) |

### QA Scenario (Q5-Q7) - Retrieval-heavy, multi-hop reasoning

| Policy | Description |
|--------|-------------|
| **Q5_evidence_topk** | Score evidence chunks by relevance, keep top-k |
| **Q6_needle_guard** | Pin lines containing question entities |
| **Q7_dedup** | Remove duplicate chunks, maximize diversity |

**Recommended QA set**: A0, A1, A2, A3, Q5, Q6 (6 arms)

### Tool Scenario (T5-T7) - Agentic tool-calling

| Policy | Description |
|--------|-------------|
| **T5_schema_pinned** | Pin tool schemas + recent outputs, fill with dialogue |
| **T6_state_pinned** | Pin extracted state variables (IDs, URLs, params) |
| **T7_trace_compress** | Compress older tool traces, keep recent verbatim |

**Recommended Tool set**: A0, A1, A2, A3, T5, T6, T7 (7 arms)

### Memory Scenario (M5-M7) - Long conversations

| Policy | Description |
|--------|-------------|
| **M5_constraint_ledger** | Maintain constraint/preference ledger + recent turns |
| **M6_topic_thread** | Retrieve relevant past turns + recent context |
| **M7_conflict_resolver** | Resolve conflicting constraints, keep latest |

**Recommended Memory set**: A0, A1, A2, A3, M5, M6, M7 (7 arms)

## Installation

```bash
# Basic installation
pip install -e .

# With OpenAI support
pip install -e ".[openai]"

# With local HuggingFace models
pip install -e ".[huggingface]"

# All backends
pip install -e ".[all]"
```

## Quick Start

### Scenario-Based API (Recommended)

```python
from dcm import get_policies_for_scenario, run_scenario_experiment
from dcm.scenarios import QAScenarioConfig

# Configure QA experiment
config = QAScenarioConfig(
    dataset="miroverse-2wiki",
    n_samples=200,
    budget_max=4096,
    budget_target=3072,
    llm_backend="openai",
    llm_model="gpt-4o-mini",
)

# Get scenario-appropriate policies
policies = get_policies_for_scenario("qa")
print(f"Using policies: {list(policies.keys())}")
# ['A0_front', 'A1_recency', 'A2_section', 'A3_facts_recency', 'Q5_evidence_topk', 'Q6_needle_guard']

# Run experiment
result = run_scenario_experiment(config)

print(f"F1: {result['metrics']['F1']:.4f}")
print(f"Avg Tokens: {result['metrics']['avg_tokens']:.1f}")
print(f"Arm Counts: {result['bandit_summary']['arm_counts']}")
```

### Compare Methods

```python
from dcm import run_scenario_comparison
from dcm.scenarios import QAScenarioConfig

config = QAScenarioConfig(n_samples=200, llm_backend="openai")

# Compare PD-TS vs baselines
results = run_scenario_comparison(config, baselines=["random", "A1_recency", "Q5_evidence_topk"])

for method, result in results.items():
    print(f"{method}: F1={result['metrics']['F1']:.4f}, Tokens={result['metrics']['avg_tokens']:.1f}")
```

### Legacy API (Backward Compatible)

```python
from dcm import ExperimentConfig, run_experiment

config = ExperimentConfig(
    dataset="miroverse-2wiki",
    n_samples=200,
    budget_max=4096,
    budget_target=3072,
    llm_backend="openai",
    llm_model="gpt-4o-mini",
)

result = run_experiment(config)
```

### Command Line

```bash
# Sanity check with dummy backend
python scripts/run_experiment.py --n_samples 50

# QA scenario with OpenAI
python scripts/run_experiment.py \
    --llm_backend openai \
    --llm_model gpt-4o-mini \
    --n_samples 200

# Compare methods
python scripts/run_experiment.py \
    --compare \
    --methods pdts random A1_recency Q5_evidence_topk

# Run with local model
python scripts/run_experiment.py \
    --llm_backend huggingface \
    --llm_model meta-llama/Llama-3.1-8B-Instruct
```

## Project Structure

```
dcm/
├── dcm/
│   ├── __init__.py           # Package exports
│   ├── segments.py           # Context segments (S, U, H, E, T, M)
│   ├── bandits.py            # PD-TS implementation
│   ├── episode.py            # Episode data structure
│   ├── experiment.py         # Legacy experiment runner
│   ├── metrics.py            # EM, F1 metrics
│   ├── tokenizer.py          # Token counting utilities
│   │
│   ├── policies/             # Context management policies
│   │   ├── base.py           # Base policies (A0-A4)
│   │   ├── qa.py             # QA policies (Q5-Q7)
│   │   ├── tool.py           # Tool policies (T5-T7)
│   │   ├── memory.py         # Memory policies (M5-M7)
│   │   └── registry.py       # Policy registry
│   │
│   ├── scenarios/            # Scenario configurations
│   │   ├── config.py         # Scenario configs
│   │   └── runner.py         # Scenario experiment runners
│   │
│   ├── llm/                  # LLM backends
│   │   ├── openai.py
│   │   ├── anthropic.py
│   │   ├── huggingface.py
│   │   └── vllm.py
│   │
│   └── data/                 # Dataset loaders
│       ├── base.py
│       └── registry.py
│
├── scripts/
│   └── run_experiment.py
├── paper.md
├── pyproject.toml
└── README.md
```

## Supported LLM Backends

| Backend | Provider | Installation |
|---------|----------|--------------|
| `openai` | OpenAI API | `pip install "dcm[openai]"` |
| `anthropic` | Anthropic API | `pip install "dcm[anthropic]"` |
| `huggingface` | Local HF models | `pip install "dcm[huggingface]"` |
| `vllm` | vLLM serving | `pip install "dcm[vllm]"` |
| `dummy` | Testing | (included) |

## Supported Datasets

### QA Datasets
- `miroverse-2wiki` - MiroVerse 2WikiMultihopQA
- `miroverse-hotpot` - MiroVerse HotpotQA
- `hotpotqa` - HotpotQA (fullwiki)
- `2wikimultihopqa` - 2WikiMultihopQA
- `narrativeqa` - NarrativeQA

### Tool Datasets
- `toolbench_i1` - ToolBench I1 (single-tool tasks)
- `toolbench_i2` - ToolBench I2 (multi-tool, same category)
- `toolbench_i3` - ToolBench I3 (multi-tool, cross-category)

### Custom Datasets
- Any HuggingFace dataset path

See [DATASETS_GUIDE.md](DATASETS_GUIDE.md) for detailed information about each dataset.

## Design Principles

1. **Keep 6-8 arms per scenario max** - Too many arms makes TS harder to learn
2. **Base arms (A0-A3) in all scenarios** - Provides consistent baselines
3. **Scenario-specific arms (Q/T/M)** - Target specific failure modes
4. **Add A4 (summarize) last** - It's expensive (requires extra LLM calls)

## Citation

```bibtex
@article{yourname2024dcm,
  title={Learning Context Window Management for LLMs via Primal-Dual Thompson Sampling},
  author={Your Name},
  year={2024}
}
```

## License

MIT
