"""
Policy Registry: Get policies organized by scenario.

Three-Scenario Experimental Design:
1. qa: Multi-hop QA (2WikiMultiHopQA) - Q1-Q5
2. tool: Agentic tool use (ToolBench) - T1-T6
3. chat: Long-horizon chat memory (PersonaBench) - C1-C5
"""

from typing import Callable, Dict, List, Optional

from .base import SegmentPolicy, get_base_policies
from .qa import get_qa_policies
from .tool import get_tool_policies
from .chat import get_chat_policies


# Recommended policy sets per scenario (5-6 policies max for interpretability)
SCENARIO_POLICIES = {
    "qa": {
        "base": ["A1_recency"],  # Q1
        "specific": ["Q2_fixed_topk", "Q4_hybrid_pin_recency", "Q5_evidence_summarization"],
        "optional": ["A2_section"],  # For comparison
        "description": "Multi-hop QA: 2WikiMultiHopQA (Q1-Q5)",
        "dataset": "2wikimultihopqa",
    },
    "tool": {
        "base": ["A1_recency", "A2_section"],  # T1, T2
        "specific": ["T3_schema_pinned", "T4_last_n_outputs", "T5_trace_compress", "T6_state_ledger"],
        "optional": [],
        "description": "Agentic tool use: ToolBench I2/I3 (T1-T6)",
        "dataset": "toolbench_i2",
    },
    "chat": {
        "base": ["A1_recency"],  # C1
        "specific": ["C2_persona_recency", "C3_periodic_summarization", "C4_topic_thread_retrieval", "C5_constraint_ledger"],
        "optional": [],
        "description": "Long-horizon chat: PersonaBench (C1-C5)",
        "dataset": "personabench",
        "status": "awaiting_dataset",
    },
}


def list_scenarios() -> List[str]:
    """List available scenarios."""
    return list(SCENARIO_POLICIES.keys())


def list_policies(scenario: Optional[str] = None) -> Dict[str, List[str]]:
    """
    List policies, optionally filtered by scenario.

    Args:
        scenario: Optional scenario name to filter by

    Returns:
        Dict with 'base', 'specific', 'optional' lists
    """
    if scenario:
        if scenario not in SCENARIO_POLICIES:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list_scenarios()}")
        return {
            "base": SCENARIO_POLICIES[scenario]["base"],
            "specific": SCENARIO_POLICIES[scenario]["specific"],
            "optional": SCENARIO_POLICIES[scenario]["optional"],
        }

    # Return all policies
    return {
        "base": ["A0_front", "A1_recency", "A2_section", "A3_facts_recency", "A4_summarize"],
        "qa": ["Q2_fixed_topk", "Q3_entity_pinning", "Q4_hybrid_pin_recency", "Q5_evidence_summarization"],
        "tool": ["T3_schema_pinned", "T4_last_n_outputs", "T5_trace_compress", "T6_state_ledger"],
        "chat": ["C2_persona_recency", "C3_periodic_summarization", "C4_topic_thread_retrieval", "C5_constraint_ledger"],
    }


def get_policies_for_scenario(
    scenario: str,
    include_optional: bool = False,
    summarize_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, SegmentPolicy]:
    """
    Get recommended policies for a scenario.

    Args:
        scenario: One of "qa", "tool", "chat"
        include_optional: Include optional policies
        summarize_fn: Function for A4 summarization (required if include_optional=True)

    Returns:
        Dict mapping policy names to policy instances

    Example:
        >>> policies = get_policies_for_scenario("qa")
        >>> policies.keys()
        dict_keys(['A1_recency', 'Q2_fixed_topk', 'Q3_entity_pinning',
                   'Q4_hybrid_pin_recency', 'Q5_evidence_summarization'])
    """
    if scenario not in SCENARIO_POLICIES:
        raise ValueError(f"Unknown scenario: {scenario}. Available: {list_scenarios()}")

    config = SCENARIO_POLICIES[scenario]

    # Check if scenario is ready
    if config.get("status") == "awaiting_dataset":
        raise NotImplementedError(f"Scenario '{scenario}' is awaiting dataset specification. Use 'qa' or 'tool' instead.")

    policies: Dict[str, SegmentPolicy] = {}

    # Get base policies
    base_policies = get_base_policies(
        summarize_fn=summarize_fn,
        include_summarize=include_optional,
    )
    for name in config["base"]:
        if name in base_policies:
            policies[name] = base_policies[name]

    # Get scenario-specific policies
    if scenario == "qa":
        specific = get_qa_policies()
    elif scenario == "tool":
        specific = get_tool_policies()
    elif scenario == "chat":
        specific = get_chat_policies()
    else:
        specific = {}

    for name in config["specific"]:
        if name in specific:
            policies[name] = specific[name]

    # Add optional policies
    if include_optional:
        # Add A4 if not already included
        if "A4_summarize" in config["optional"] and "A4_summarize" in base_policies:
            policies["A4_summarize"] = base_policies["A4_summarize"]

        # Add optional specific policies
        for name in config["optional"]:
            if name in specific and name not in policies:
                policies[name] = specific[name]
            # Also check base policies for optional items
            if name in base_policies and name not in policies:
                policies[name] = base_policies[name]

    return policies


def get_all_policies(
    summarize_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, SegmentPolicy]:
    """
    Get all available policies across all scenarios.

    Args:
        summarize_fn: Function for A4 summarization

    Returns:
        Dict mapping policy names to policy instances
    """
    policies: Dict[str, SegmentPolicy] = {}

    # Base policies
    policies.update(get_base_policies(summarize_fn=summarize_fn, include_summarize=True))

    # Scenario-specific policies
    policies.update(get_qa_policies())
    policies.update(get_tool_policies())
    policies.update(get_chat_policies())

    return policies


def get_policy_description(name: str) -> str:
    """Get description for a policy by name."""
    all_policies = get_all_policies()
    if name in all_policies:
        return all_policies[name].description
    return f"Unknown policy: {name}"
