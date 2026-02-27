"""
DCM: Dynamic Context Management for LLMs via Primal-Dual Thompson Sampling.

A framework for learning adaptive context window management strategies
under token budget constraints.
"""

__version__ = "0.1.0"

# Core data structures
from .episode import Episode, render_episode
from .segments import (
    ContextSegments,
    ChatTurn,
    EvidenceChunk,
    ToolCall,
    RenderingMetadata,
    segments_from_episode,
    extract_entities,
    extract_state_variables,
    extract_constraints,
)

# Bandit algorithms
from .bandits import (
    BetaPosterior,
    PDTSConfig,
    PrimalDualTS,
    FixedPolicyBaseline,
    RandomPolicyBaseline,
)

# Tokenizer
from .tokenizer import TokenCounter, count_tokens, truncate_to_tokens, keep_last_k_tokens

# Metrics
from .metrics import exact_match, f1_score, normalize_answer, MetricsTracker

# Answer parsing
from .answer_parsing import parse_answer, extract_answer_xml, extract_answer_json

# Rewards
from .rewards import RewardFunction, ExactMatchReward, F1ScoreReward, get_reward_function

# LLM processing
from .llm_processing import LLMProcessor

# Policies
from .policies import (
    SegmentPolicy,
    # Base (A0-A4)
    A0_FrontTruncate,
    A1_RecencyTruncate,
    A2_SectionAllocation,
    A3_PinnedFactsRecency,
    A4_SummarizeThenPack,
    get_base_policies,
    # QA (Q0, Q2-Q5, Q7)
    Q2_FixedTopKEvidence,
    Q3_EntityPinning,
    Q4_HybridPinRecency,
    Q5_EvidenceSummarization,
    get_qa_policies,
    # Tool (T3-T6)
    T3_ToolSchemaPinned,
    T4_LastNToolOutputs,
    T5_ToolTraceCompression,
    T6_ToolStateLedger,
    get_tool_policies,
    # Registry
    get_policies_for_scenario,
    list_scenarios,
    list_policies,
)

# LLM backends
from .llm import LLMBackend, GenerationConfig, get_backend
