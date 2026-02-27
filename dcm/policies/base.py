"""
Base Policies (A0-A4): Shared across all scenarios.

These provide consistent baselines and work across QA, tool, and memory scenarios.
"""

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Any, Union, Tuple

from ..segments import (
    ContextSegments,
    RenderingMetadata,
    compute_rendering_metadata,
    extract_entities,
    extract_constraints,
)
from ..tokenizer import count_tokens, truncate_to_tokens, keep_last_k_tokens


class SegmentPolicy(ABC):
    """
    Abstract base class for segment-based context policies.

    Each policy takes ContextSegments and a token budget, and returns
    a rendered prompt string that fits within the budget.
    """

    name: str = "base"
    description: str = "Base policy"

    @abstractmethod
    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        """
        Render segments into a prompt string within token budget.

        Args:
            segments: ContextSegments object containing all available context
            budget_tokens: Maximum tokens for the output prompt
            return_metadata: If True, return (prompt, metadata) tuple

        Returns:
            Prompt string ready for LLM input, or (prompt, metadata) tuple
        """
        pass

    def _compute_metadata(
        self,
        segments: ContextSegments,
        rendered_prompt: str,
        budget_tokens: int,
    ) -> RenderingMetadata:
        """
        Helper to compute rendering metadata.

        Args:
            segments: Original context segments
            rendered_prompt: Final rendered prompt
            budget_tokens: Token budget

        Returns:
            RenderingMetadata object
        """
        return compute_rendering_metadata(
            policy_name=self.name,
            segments=segments,
            rendered_prompt=rendered_prompt,
            budget_tokens=budget_tokens,
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"


class A0_FrontTruncate(SegmentPolicy):
    """
    A0: Front Truncate

    Keep earliest content up to budget.
    Useful baseline; often performs poorly but informative for comparison.
    """

    name = "A0_front"
    description = "Keep earliest tokens up to budget"

    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Always include system and query (pinned)
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20  # Reserve for "Answer:"

        # Concatenate all content in order
        content_parts = []
        if segments.evidence:
            content_parts.append(segments.render_evidence())
        if segments.history:
            content_parts.append(segments.render_history())
        if segments.tool_traces:
            content_parts.append(segments.render_tool_traces())
        if segments.memory:
            content_parts.append(segments.render_memory())

        content = "\n".join(content_parts)
        content = truncate_to_tokens(content, remaining)

        parts.append(content)
        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class A1_RecencyTruncate(SegmentPolicy):
    """
    A1: Recency Truncate (Keep-Last-K)

    Keep most recent content + pinned segments.
    Strong baseline that works well in real systems.
    """

    name = "A1_recency"
    description = "Keep most recent tokens + pinned segments"

    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        # Concatenate all content
        content_parts = []
        if segments.memory:
            content_parts.append(segments.render_memory())
        if segments.tool_traces:
            content_parts.append(segments.render_tool_traces())
        if segments.evidence:
            content_parts.append(segments.render_evidence())
        if segments.history:
            content_parts.append(segments.render_history())

        content = "\n".join(content_parts)
        # Keep LAST tokens (recency)
        content = keep_last_k_tokens(content, remaining)

        parts.append(content)
        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class A2_SectionAllocation(SegmentPolicy):
    """
    A2: Section-Aware Fixed Allocation

    Allocate budget by fixed ratios across segments.
    Example: S+U pinned; 50% to most relevant segment, 50% to recency.
    """

    name = "A2_section"
    description = "Fixed allocation: 50% relevant segment, 50% recency"

    def __init__(self, primary_ratio: float = 0.5):
        self.primary_ratio = primary_ratio

    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        primary_budget = int(remaining * self.primary_ratio)
        recency_budget = remaining - primary_budget

        # Determine primary segment (most content)
        segment_sizes = {
            "evidence": segments.get_evidence_tokens(),
            "history": segments.get_history_tokens(),
            "tool": segments.get_tool_tokens(),
        }
        primary_segment = max(segment_sizes, key=segment_sizes.get)

        # Render primary segment (truncated to budget)
        if primary_segment == "evidence" and segments.evidence:
            primary_content = truncate_to_tokens(segments.render_evidence(), primary_budget)
        elif primary_segment == "history" and segments.history:
            primary_content = truncate_to_tokens(segments.render_history(), primary_budget)
        elif primary_segment == "tool" and segments.tool_traces:
            primary_content = truncate_to_tokens(segments.render_tool_traces(), primary_budget)
        else:
            primary_content = ""

        # Render recency from remaining content
        recency_parts = []
        if primary_segment != "evidence" and segments.evidence:
            recency_parts.append(segments.render_evidence())
        if primary_segment != "history" and segments.history:
            recency_parts.append(segments.render_history())
        if primary_segment != "tool" and segments.tool_traces:
            recency_parts.append(segments.render_tool_traces())

        recency_content = keep_last_k_tokens("\n".join(recency_parts), recency_budget)

        if primary_content:
            parts.append(primary_content)
        if recency_content:
            parts.append(recency_content)
        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class A3_PinnedFactsRecency(SegmentPolicy):
    """
    A3: Pinned Facts + Recency

    Extract facts/constraints/entities/numbers from all content,
    then fill remaining budget with last K tokens.

    This is the workhorse policy across all scenarios.
    """

    name = "A3_facts_recency"
    description = "Pin extracted facts/entities, fill with recency"

    def __init__(
        self,
        max_facts: int = 20,
        fact_budget_ratio: float = 0.4,
        use_llm_extraction: bool = False,
        llm_backend: Optional[Any] = None,
    ):
        """
        Args:
            max_facts: Maximum facts/constraints to keep
            fact_budget_ratio: Ratio of budget for facts section
            use_llm_extraction: Use LLM for extraction (better quality)
            llm_backend: LLM backend for extraction
        """
        self.max_facts = max_facts
        self.fact_budget_ratio = fact_budget_ratio
        self.use_llm_extraction = use_llm_extraction
        self.llm_backend = llm_backend

        # Initialize LLM processor if available
        self.llm_processor = None
        if use_llm_extraction and llm_backend is not None:
            try:
                from ..llm_processing import LLMProcessor
                self.llm_processor = LLMProcessor(
                    llm_backend,
                    fallback_to_regex=True,  # Enable fallback after retries
                    max_retries=5,  # Retry throttling errors 5 times
                    retry_delay=2.0,  # Start with 2s delay
                )
            except Exception as e:
                print(f"Warning: Could not initialize LLM processor: {e}")
                print("Falling back to regex-based extraction.")

    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        fact_budget = int(remaining * self.fact_budget_ratio)
        recency_budget = remaining - fact_budget

        # Collect all text for entity/fact extraction
        all_text = segments.user_query + "\n"
        for chunk in segments.evidence:
            all_text += chunk.to_string() + "\n"
        for turn in segments.history:
            all_text += turn.to_string() + "\n"
        for trace in segments.tool_traces:
            all_text += trace.to_verbose() + "\n"

        # Extract entities and constraints
        if self.llm_processor is not None:
            # Use LLM-based extraction
            entities = self.llm_processor.extract_entities(all_text, top_k=30)
            constraints = self.llm_processor.extract_constraints(all_text)
        else:
            # Use regex-based extraction (fallback)
            entities = extract_entities(all_text, top_k=30)
            constraints = extract_constraints(all_text)

        # Build facts section
        facts_lines = []
        if entities:
            facts_lines.append("Key entities: " + ", ".join(entities[:15]))
        if constraints:
            facts_lines.extend(constraints[:self.max_facts])
        if segments.memory:
            facts_lines.extend(segments.memory[:5])

        facts_text = "\n".join(facts_lines)
        facts_text = truncate_to_tokens(facts_text, fact_budget)

        if facts_text.strip():
            parts.append("[EVIDENCE]\n" + facts_text + "\n")

        # Fill with recency
        recency_parts = []
        if segments.evidence:
            recency_parts.append(segments.render_evidence())
        if segments.history:
            recency_parts.append(segments.render_history())
        if segments.tool_traces:
            recency_parts.append(segments.render_tool_traces())

        recency_content = keep_last_k_tokens("\n".join(recency_parts), recency_budget)

        if recency_content.strip():
            parts.append("[CONTEXT]\n" + recency_content + "\n")

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class A4_SummarizeThenPack(SegmentPolicy):
    """
    A4: Summarize-Then-Pack (Compression Arm)

    Create a memory block by summarizing older content,
    then pack S + U + M + recency.

    Note: This is expensive (requires LLM call) but important for long contexts.
    """

    name = "A4_summarize"
    description = "Summarize older content, pack with recent context"

    def __init__(
        self,
        summarize_fn: Optional[Callable[[str], str]] = None,
        summary_budget_ratio: float = 0.3,
    ):
        """
        Args:
            summarize_fn: Function to summarize text. If None, uses simple extraction.
            summary_budget_ratio: Fraction of budget for summary
        """
        self.summarize_fn = summarize_fn
        self.summary_budget_ratio = summary_budget_ratio

    def _default_summarize(self, text: str, max_tokens: int) -> str:
        """Fallback summarization: extract key sentences."""
        sentences = text.replace("\n", " ").split(". ")
        # Score sentences by entity density
        scored = []
        for sent in sentences:
            entities = extract_entities(sent, top_k=10)
            scored.append((len(entities), sent))
        scored.sort(reverse=True)

        summary_parts = []
        tokens_used = 0
        for _, sent in scored:
            sent_tokens = count_tokens(sent)
            if tokens_used + sent_tokens > max_tokens:
                break
            summary_parts.append(sent)
            tokens_used += sent_tokens

        return ". ".join(summary_parts)

    def render(
        self,
        segments: ContextSegments,
        budget_tokens: int,
        return_metadata: bool = False,
    ) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        summary_budget = int(remaining * self.summary_budget_ratio)
        recency_budget = remaining - summary_budget

        # Collect older content for summarization
        older_content = []
        if segments.evidence:
            older_content.append(segments.render_evidence())
        if len(segments.history) > 3:
            # Summarize older history, keep recent
            older_history = segments.history[:-3]
            older_content.append("\n".join(t.to_string() for t in older_history))
        if segments.tool_traces and len(segments.tool_traces) > 2:
            older_traces = segments.tool_traces[:-2]
            older_content.append("\n".join(t.to_verbose() for t in older_traces))

        older_text = "\n".join(older_content)

        # Summarize
        if self.summarize_fn and older_text.strip():
            summary = self.summarize_fn(older_text)
        elif older_text.strip():
            summary = self._default_summarize(older_text, summary_budget)
        else:
            summary = ""

        summary = truncate_to_tokens(summary, summary_budget)

        if summary.strip():
            parts.append("[SUMMARY]\n" + summary + "\n")

        # Add recent content
        recent_parts = []
        if segments.history and len(segments.history) >= 3:
            recent_history = segments.history[-3:]
            recent_parts.append("\n".join(t.to_string() for t in recent_history))
        elif segments.history:
            recent_parts.append(segments.render_history())

        if segments.tool_traces and len(segments.tool_traces) >= 2:
            recent_traces = segments.tool_traces[-2:]
            recent_parts.append("\n".join(t.to_verbose() for t in recent_traces))
        elif segments.tool_traces:
            recent_parts.append(segments.render_tool_traces())

        recent_content = truncate_to_tokens("\n".join(recent_parts), recency_budget)

        if recent_content.strip():
            parts.append("[RECENT]\n" + recent_content + "\n")

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


def get_base_policies(
    summarize_fn: Optional[Callable[[str], str]] = None,
    include_summarize: bool = False,
    use_llm_processing: bool = False,
    llm_backend: Optional[Any] = None,
) -> Dict[str, SegmentPolicy]:
    """
    Get base policies (A0-A4).

    Args:
        summarize_fn: Function for A4 summarization (overrides LLM if provided)
        include_summarize: Whether to include A4 (expensive)
        use_llm_processing: Enable LLM-based extraction/summarization
        llm_backend: LLM backend for processing

    Returns:
        Dict mapping policy names to policy instances
    """
    policies = {
        "A0_front": A0_FrontTruncate(),
        "A1_recency": A1_RecencyTruncate(),
        "A2_section": A2_SectionAllocation(),
    }

    # A3 with LLM extraction
    if use_llm_processing and llm_backend is not None:
        policies["A3_facts_recency"] = A3_PinnedFactsRecency(
            use_llm_extraction=True,
            llm_backend=llm_backend,
        )
    else:
        policies["A3_facts_recency"] = A3_PinnedFactsRecency()

    # A4 with LLM summarization
    if include_summarize:
        # If custom summarize_fn provided, use it (takes priority)
        if summarize_fn is not None:
            policies["A4_summarize"] = A4_SummarizeThenPack(summarize_fn=summarize_fn)
        # Otherwise, if LLM backend available, create LLM-based summarizer
        elif use_llm_processing and llm_backend is not None:
            from ..llm_processing import LLMProcessor
            processor = LLMProcessor(
                llm_backend,
                fallback_to_regex=True,
                max_retries=3,
                retry_delay=2.0,
            )
            # Create summarize function that accepts text and returns summary
            def llm_summarize_fn(text: str) -> str:
                return processor.summarize(text, max_tokens=200)
            policies["A4_summarize"] = A4_SummarizeThenPack(summarize_fn=llm_summarize_fn)
        # Otherwise, use default extractive summarization
        else:
            policies["A4_summarize"] = A4_SummarizeThenPack()

    return policies
