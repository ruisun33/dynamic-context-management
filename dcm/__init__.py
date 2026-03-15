"""
DCM: Dynamic Context Management for LLMs via Primal-Dual Thompson Sampling

A framework for learning adaptive context window management strategies.
"""

__version__ = "0.1.0"

# Core metrics
from .metrics import exact_match, f1_score, normalize_answer, MetricsTracker

# Episode and segments
from .episode import Episode, render_episode
from .segments import (
    ContextSegments,
    ChatTurn,
    EvidenceChunk,
    ToolCall,
    segments_from_episode,
    extract_entities,
    extract_state_variables,
    extract_constraints,
)

# Bandits
from .bandits import (
    BetaPosterior,
    PDTSConfig,
    PrimalDualTS,
    FixedPolicyBaseline,
    RandomPolicyBaseline,
)

# Tokenizer
from .tokenizer import (
    TokenCounter,
    count_tokens,
    truncate_to_tokens,
    keep_last_k_tokens,
)

# Policies
from .policies import (
    SegmentPolicy,
    # Base policies (A0-A4)
    A0_FrontTruncate,
    A1_RecencyTruncate,
    A2_SectionAllocation,
    A3_PinnedFactsRecency,
    A4_SummarizeThenPack,
    get_base_policies,
    # QA policies (Q2-Q5)
    Q2_FixedTopKEvidence,
    Q3_EntityPinning,
    Q4_HybridPinRecency,
    Q5_EvidenceSummarization,
    get_qa_policies,
    # Tool policies (T3-T6)
    T3_ToolSchemaPinned,
    T4_LastNToolOutputs,
    T5_ToolTraceCompression,
    T6_ToolStateLedger,
    get_tool_policies,
    # Chat policies (C2-C5)
    C2_PersonaRecency,
    C3_PeriodicSummarization,
    C4_TopicThreadRetrieval,
    C5_ConstraintLedger,
    get_chat_policies,
    # Registry
    get_policies_for_scenario,
    list_scenarios,
    list_policies,
    SCENARIO_POLICIES,
)

__all__ = [
    "__version__",
    # Metrics
    "exact_match", "f1_score", "normalize_answer", "MetricsTracker",
    # Episode and segments
    "Episode", "render_episode",
    "ContextSegments", "ChatTurn", "EvidenceChunk", "ToolCall",
    "segments_from_episode", "extract_entities", "extract_state_variables", "extract_constraints",
    # Bandits
    "BetaPosterior", "PDTSConfig", "PrimalDualTS", "FixedPolicyBaseline", "RandomPolicyBaseline",
    # Tokenizer
    "TokenCounter", "count_tokens", "truncate_to_tokens", "keep_last_k_tokens",
    # Policies
    "SegmentPolicy",
    "A0_FrontTruncate", "A1_RecencyTruncate", "A2_SectionAllocation",
    "A3_PinnedFactsRecency", "A4_SummarizeThenPack", "get_base_policies",
    "Q2_FixedTopKEvidence", "Q3_EntityPinning", "Q4_HybridPinRecency",
    "Q5_EvidenceSummarization", "get_qa_policies",
    "T3_ToolSchemaPinned", "T4_LastNToolOutputs", "T5_ToolTraceCompression",
    "T6_ToolStateLedger", "get_tool_policies",
    "C2_PersonaRecency", "C3_PeriodicSummarization", "C4_TopicThreadRetrieval",
    "C5_ConstraintLedger", "get_chat_policies",
    "get_policies_for_scenario", "list_scenarios", "list_policies", "SCENARIO_POLICIES",
]
