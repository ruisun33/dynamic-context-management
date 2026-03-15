"""
Chat/Memory Policies (C2-C5): For long-horizon conversational scenarios.

Scenario: Long-horizon Chat Memory (PersonaBench)
Goal: Maintain persona consistency and constraint adherence across long conversations.

Segment types:
- System prompt
- Persona / constraint segment
- Dialog history
- Optional constraint ledger
- Optional summary

Note: C1 (Recency truncation) comes from base.py (A1_RecencyTruncate)
"""

from typing import Dict, List, Optional, Union, Tuple

from .base import SegmentPolicy
from ..segments import ContextSegments, RenderingMetadata
from ..tokenizer import count_tokens, truncate_to_tokens, keep_last_k_tokens


class C2_PersonaRecency(SegmentPolicy):
    """
    C2: Persona + Recency

    Always include persona/constraints, rest is recent dialog.

    Purpose: Baseline that preserves core persona while dropping old turns.
    """

    name = "C2_persona_recency"
    description = "Always include persona, rest recent dialog"

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        # TODO: Implement when PersonaBench dataset is ready
        raise NotImplementedError("C2_PersonaRecency will be implemented with PersonaBench dataset")


class C3_PeriodicSummarization(SegmentPolicy):
    """
    C3: Periodic Summarization

    Summarize history every T turns, keeping recent turns verbatim.

    Purpose: Tests compression over long conversations.
    """

    name = "C3_periodic_summarization"
    description = "Summarize history every T turns"

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        # TODO: Implement when PersonaBench dataset is ready
        raise NotImplementedError("C3_PeriodicSummarization will be implemented with PersonaBench dataset")


class C4_TopicThreadRetrieval(SegmentPolicy):
    """
    C4: Topic-Thread Retrieval

    Retrieve past turns relevant to current query, plus recent context.

    Purpose: Tests selective retrieval vs full history.
    """

    name = "C4_topic_thread_retrieval"
    description = "Retrieve relevant past turns + recent context"

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        # TODO: Implement when PersonaBench dataset is ready
        raise NotImplementedError("C4_TopicThreadRetrieval will be implemented with PersonaBench dataset")


class C5_ConstraintLedger(SegmentPolicy):
    """
    C5: Constraint Ledger

    Structured ledger of persona facts and constraints.

    Format:
    [PERSONA CONSTRAINTS]
    - constraint_1
    - constraint_2
    - preference_1

    Purpose: Similar to T6 but for conversational constraints.
    """

    name = "C5_constraint_ledger"
    description = "Structured ledger of persona facts"

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        # TODO: Implement when PersonaBench dataset is ready
        raise NotImplementedError("C5_ConstraintLedger will be implemented with PersonaBench dataset")


def get_chat_policies() -> Dict[str, SegmentPolicy]:
    """
    Get Chat/Memory policies (C2-C5) for PersonaBench.

    Policies:
    - C2: Persona + recency (baseline with persona pinning)
    - C3: Periodic summarization (compression over time)
    - C4: Topic-thread retrieval (selective recall)
    - C5: Constraint ledger (structured constraints)

    Note: C1 (Recency truncation) comes from base.py (A1_RecencyTruncate)

    Returns:
        Dict mapping policy names to policy instances
    """
    return {
        "C2_persona_recency": C2_PersonaRecency(),
        "C3_periodic_summarization": C3_PeriodicSummarization(),
        "C4_topic_thread_retrieval": C4_TopicThreadRetrieval(),
        "C5_constraint_ledger": C5_ConstraintLedger(),
    }
