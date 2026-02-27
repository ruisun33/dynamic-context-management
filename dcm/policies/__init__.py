"""
Context Management Policies (Arms) for PD-TS.

Three-Scenario Experimental Design:
1. qa: Multi-hop QA (2WikiMultiHopQA) - Q1-Q5
2. tool: Agentic tool use (ToolBench) - T1-T6
3. chat: Long-horizon chat memory (PersonaBench) - C1-C5

Usage:
    from dcm.policies import get_policies_for_scenario

    # Multi-hop QA (ready)
    policies = get_policies_for_scenario("qa")

    # Agentic tool use (ready)
    policies = get_policies_for_scenario("tool")

    # Chat memory (awaiting dataset)
    # policies = get_policies_for_scenario("chat")
"""

from .base import (
    SegmentPolicy,
    A0_FrontTruncate,
    A1_RecencyTruncate,
    A2_SectionAllocation,
    A3_PinnedFactsRecency,
    A4_SummarizeThenPack,
    get_base_policies,
)

from .qa import (
    Q2_FixedTopKEvidence,
    Q3_EntityPinning,
    Q4_HybridPinRecency,
    Q5_EvidenceSummarization,
    get_qa_policies,
)

from .tool import (
    T3_ToolSchemaPinned,
    T4_LastNToolOutputs,
    T5_ToolTraceCompression,
    T6_ToolStateLedger,
    get_tool_policies,
)

from .chat import (
    C2_PersonaRecency,
    C3_PeriodicSummarization,
    C4_TopicThreadRetrieval,
    C5_ConstraintLedger,
    get_chat_policies,
)

from .registry import (
    get_policies_for_scenario,
    list_scenarios,
    list_policies,
    SCENARIO_POLICIES,
)

__all__ = [
    # Base class
    "SegmentPolicy",
    # Base policies (A0-A4)
    "A0_FrontTruncate",
    "A1_RecencyTruncate",
    "A2_SectionAllocation",
    "A3_PinnedFactsRecency",
    "A4_SummarizeThenPack",
    "get_base_policies",
    # QA policies (Q2-Q5)
    "Q2_FixedTopKEvidence",
    "Q3_EntityPinning",
    "Q4_HybridPinRecency",
    "Q5_EvidenceSummarization",
    "get_qa_policies",
    # Tool policies (T3-T6)
    "T3_ToolSchemaPinned",
    "T4_LastNToolOutputs",
    "T5_ToolTraceCompression",
    "T6_ToolStateLedger",
    "get_tool_policies",
    # Chat policies (C2-C5)
    "C2_PersonaRecency",
    "C3_PeriodicSummarization",
    "C4_TopicThreadRetrieval",
    "C5_ConstraintLedger",
    "get_chat_policies",
    # Registry
    "get_policies_for_scenario",
    "list_scenarios",
    "list_policies",
    "SCENARIO_POLICIES",
]
