"""
Tool-Specific Policies (T5-T7): For agentic tool-calling scenarios.

The #1 failure mode is losing tool schemas or critical tool outputs.
"""

import json
import re
from typing import Dict, List, Optional, Union, Tuple

from .base import SegmentPolicy
from ..segments import ContextSegments, ToolCall, extract_state_variables, RenderingMetadata
from ..tokenizer import count_tokens, truncate_to_tokens, keep_last_k_tokens


class T3_ToolSchemaPinned(SegmentPolicy):
    """
    T3: Tool-Schema Pinning

    Always include:
    - Full schemas for tools that have been USED
    - Last N tool outputs
    - Current question

    Drop:
    - Unused tool schemas
    - Older reasoning

    Purpose: Prevents malformed tool calls by preserving schemas.
    """

    name = "T3_schema_pinned"
    description = "Pin schemas for used tools + recent outputs"

    def __init__(self, last_n_outputs: int = 3, schema_budget_ratio: float = 0.3):
        self.last_n_outputs = last_n_outputs
        self.schema_budget_ratio = schema_budget_ratio

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Always pin system and query
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        # Allocate budget
        schema_budget = int(remaining * self.schema_budget_ratio)
        output_budget = int(remaining * 0.4)
        recency_budget = remaining - schema_budget - output_budget

        # 1. Tool schemas - ONLY for used tools
        if segments.tool_schemas and segments.tool_traces:
            # Filter to only used tools
            used_tool_names = {trace.name for trace in segments.tool_traces}

            # Render only used tool schemas
            schema_lines = ["[TOOLS]\n"]
            for schema in segments.tool_schemas:
                if isinstance(schema, dict) and schema.get('name') in used_tool_names:
                    schema_lines.append(json.dumps(schema, indent=2))
                    schema_lines.append("\n")

            schema_text = "".join(schema_lines)
            schema_text = truncate_to_tokens(schema_text, schema_budget)
            parts.append(schema_text)

        # 2. Last N tool outputs (most important for state)
        if segments.tool_traces:
            recent_traces = segments.tool_traces[-self.last_n_outputs:]
            traces_text = "[TOOL TRACE]\n"
            for trace in recent_traces:
                traces_text += trace.to_verbose() + "\n---\n"
            traces_text = truncate_to_tokens(traces_text, output_budget)
            parts.append(traces_text)

        # 3. Fill with dialogue recency
        if segments.history:
            history_text = segments.render_history()
            history_text = keep_last_k_tokens(history_text, recency_budget)
            if history_text.strip():
                parts.append(history_text)

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class T4_LastNToolOutputs(SegmentPolicy):
    """
    T4: Last-N Tool Outputs

    Always include:
    - Minimal schemas (just tool names, or brief descriptions)
    - Outputs from the last N tool calls

    Drop:
    - Full schema details
    - Older outputs and reasoning

    Purpose: Tests whether recent tool state is sufficient.
    Fails when early outputs are required later.
    """

    name = "T4_last_n_outputs"
    description = "Keep last N tool outputs with minimal schemas"

    def __init__(self, last_n_outputs: int = 3):
        self.last_n_outputs = last_n_outputs

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Always pin system and query
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        # 1. Minimal tool schemas (just names + brief description)
        if segments.tool_schemas and segments.tool_traces:
            used_tool_names = {trace.name for trace in segments.tool_traces}

            schema_lines = ["[TOOLS]\n"]
            for schema in segments.tool_schemas:
                if isinstance(schema, dict) and schema.get('name') in used_tool_names:
                    name = schema.get('name', 'unknown')
                    desc = schema.get('description', '')[:100]  # Brief description only
                    schema_lines.append(f"- {name}: {desc}\n")

            minimal_schema = "".join(schema_lines)
            minimal_budget = min(200, int(remaining * 0.15))  # Small budget for minimal schemas
            minimal_schema = truncate_to_tokens(minimal_schema, minimal_budget)
            parts.append(minimal_schema + "\n")
            remaining -= count_tokens(minimal_schema)

        # 2. Last N tool outputs (verbatim)
        if segments.tool_traces:
            recent_traces = segments.tool_traces[-self.last_n_outputs:]
            traces_text = "[TOOL TRACE]\n"
            for trace in recent_traces:
                traces_text += trace.to_verbose() + "\n---\n"

            output_budget = int(remaining * 0.7)  # Most budget to outputs
            traces_text = truncate_to_tokens(traces_text, output_budget)
            parts.append(traces_text)
            remaining -= count_tokens(traces_text)

        # 3. Fill with dialogue recency (if any budget left)
        if segments.history and remaining > 50:
            history_text = keep_last_k_tokens(segments.render_history(), remaining)
            if history_text.strip():
                parts.append(history_text)

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class T5_ToolTraceCompression(SegmentPolicy):
    """
    T5: Tool-Trace Summarization

    Summarize all tool interactions older than the last step into
    a compact structured summary.

    Keep:
    - Tool schemas
    - Most recent tool output verbatim

    Purpose: Common real-world heuristic. Tests brittleness of
    summarization under tight budgets.
    """

    name = "T5_trace_compress"
    description = "Compress older tool traces, keep recent verbatim"

    def __init__(
        self,
        verbatim_last_n: int = 2,
        max_compressed_traces: int = 10,
        use_llm_compression: bool = False,
        llm_backend: Optional[any] = None,
    ):
        """
        Args:
            verbatim_last_n: Number of recent traces to keep verbatim
            max_compressed_traces: Maximum number of older traces to compress
            use_llm_compression: Use LLM for trace compression (better quality)
            llm_backend: LLM backend for compression
        """
        self.verbatim_last_n = verbatim_last_n
        self.max_compressed_traces = max_compressed_traces
        self.use_llm_compression = use_llm_compression
        self.llm_backend = llm_backend

        # Initialize LLM processor if available
        self.llm_processor = None
        if use_llm_compression and llm_backend is not None:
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
                print("Falling back to extractive compression.")

    def _compress_trace_extractive(self, trace: ToolCall) -> str:
        """Create compact representation of a tool call using extractive compression."""
        # Compact args (truncate long values)
        args_parts = []
        for k, v in trace.arguments.items():
            v_str = str(v)
            if len(v_str) > 30:
                v_str = v_str[:27] + "..."
            args_parts.append(f"{k}={v_str}")
        args_str = ", ".join(args_parts)

        # Compact result
        if trace.error:
            result_str = f"ERROR: {trace.error[:50]}"
        elif trace.result is None:
            result_str = "null"
        elif isinstance(trace.result, dict):
            # Extract key fields
            key_fields = {k: v for k, v in list(trace.result.items())[:3]}
            result_str = json.dumps(key_fields)[:100]
        elif isinstance(trace.result, list):
            result_str = f"[{len(trace.result)} items]"
        else:
            result_str = str(trace.result)[:100]

        return f"  {trace.name}({args_str}) -> {result_str}"

    def _compress_trace_llm(self, trace: ToolCall) -> str:
        """Create LLM-based summary of a tool call."""
        if self.llm_processor is None:
            return self._compress_trace_extractive(trace)

        try:
            # Build full trace representation
            trace_text = trace.to_verbose()

            # Use LLM to summarize tool trace
            summary = self.llm_processor.summarize_tool_trace(trace_text, max_tokens=100)

            # Fallback to extractive if LLM fails
            if not summary or len(summary) > len(trace_text):
                return self._compress_trace_extractive(trace)

            return f"  {summary}"

        except Exception as e:
            # Fallback to extractive compression
            return self._compress_trace_extractive(trace)

    def _compress_trace(self, trace: ToolCall) -> str:
        """Create compact representation of a tool call."""
        if self.use_llm_compression and self.llm_processor is not None:
            return self._compress_trace_llm(trace)
        else:
            return self._compress_trace_extractive(trace)

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        # Tool schemas (important for agents)
        if segments.tool_schemas:
            schema_budget = int(remaining * 0.25)
            schema_text = truncate_to_tokens(segments.render_tool_schemas(), schema_budget)
            parts.append(schema_text)
            remaining -= count_tokens(schema_text)

        if segments.tool_traces:
            # Split into compressed (older) and verbatim (recent)
            if len(segments.tool_traces) > self.verbatim_last_n:
                older_traces = segments.tool_traces[:-self.verbatim_last_n]
                recent_traces = segments.tool_traces[-self.verbatim_last_n:]
            else:
                older_traces = []
                recent_traces = segments.tool_traces

            # Compressed older traces
            if older_traces:
                compressed_budget = int(remaining * 0.3)
                compressed_lines = ["[TOOL TRACE]"]
                for trace in older_traces[-self.max_compressed_traces:]:
                    compressed_lines.append(self._compress_trace(trace))

                compressed_text = truncate_to_tokens("\n".join(compressed_lines), compressed_budget)
                parts.append(compressed_text + "\n")
                remaining -= count_tokens(compressed_text)

            # Verbatim recent traces
            if recent_traces:
                verbatim_budget = int(remaining * 0.5)
                verbatim_lines = ["[TOOL TRACE]"]
                for trace in recent_traces:
                    verbatim_lines.append(trace.to_verbose())
                    verbatim_lines.append("---")

                verbatim_text = truncate_to_tokens("\n".join(verbatim_lines), verbatim_budget)
                parts.append(verbatim_text + "\n")
                remaining -= count_tokens(verbatim_text)

        # Fill with history recency
        if segments.history and remaining > 50:
            history_text = keep_last_k_tokens(segments.render_history(), remaining)
            if history_text.strip():
                parts.append(history_text)

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


class T6_ToolStateLedger(SegmentPolicy):
    """
    T6: Tool-State Ledger

    Maintain a compact structured ledger extracted from tool outputs.

    Format:
    [TOOL STATE]
    key_1 = value_1
    key_2 = value_2

    Include:
    - Schemas (used tools only)
    - Structured ledger
    - Minimal recent context

    Drop:
    - Full historical tool traces

    Purpose: Preserves exact values. Low token cost. Strong under tight budgets.
    This is a KEY DIFFERENTIATING POLICY.
    """

    name = "T6_state_ledger"
    description = "Structured ledger of key tool state"

    def __init__(
        self,
        max_state_items: int = 30,
        state_budget_ratio: float = 0.35,
        use_llm_extraction: bool = False,
        llm_backend: Optional[any] = None,
    ):
        """
        Args:
            max_state_items: Maximum state items to keep
            state_budget_ratio: Ratio of budget for state ledger
            use_llm_extraction: Use LLM for state extraction (better quality)
            llm_backend: LLM backend for extraction
        """
        self.max_state_items = max_state_items
        self.state_budget_ratio = state_budget_ratio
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

    def render(self, segments: ContextSegments, budget_tokens: int, return_metadata: bool = False) -> Union[str, Tuple[str, RenderingMetadata]]:
        parts = []

        # Pinned segments
        if segments.system:
            parts.append(segments.render_system())
        parts.append(segments.render_user_query())

        pinned_tokens = count_tokens("".join(parts))
        remaining = budget_tokens - pinned_tokens - 20

        state_budget = int(remaining * self.state_budget_ratio)
        recency_budget = remaining - state_budget

        # Collect all text for state extraction
        all_text = segments.user_query + "\n"
        for trace in segments.tool_traces:
            all_text += trace.to_verbose() + "\n"
        for turn in segments.history:
            all_text += turn.to_string() + "\n"

        # Extract state variables
        if self.llm_processor is not None:
            # Use LLM-based extraction
            state_vars = self.llm_processor.extract_state(all_text)
        else:
            # Use regex-based extraction (fallback)
            state_vars = extract_state_variables(all_text)

            # Also extract specific patterns common in tool outputs
            # URLs
            urls = re.findall(r'https?://[^\s<>"{}|\\^`\[\]]+', all_text)
            for i, url in enumerate(urls[:5]):
                state_vars[f"url_{i}"] = url

            # File paths
            paths = re.findall(r'[/\\][\w./\\-]+\.\w+', all_text)
            for i, path in enumerate(paths[:5]):
                state_vars[f"file_{i}"] = path

        # Build state ledger (using = format per recommendation)
        state_lines = ["[TOOLS]"]
        for k, v in list(state_vars.items())[:self.max_state_items]:
            state_lines.append(f"{k} = {v}")

        state_text = truncate_to_tokens("\n".join(state_lines), state_budget)
        parts.append(state_text + "\n")

        # Include minimal schemas for used tools
        if segments.tool_schemas and segments.tool_traces:
            used_tool_names = {trace.name for trace in segments.tool_traces}
            schema_lines = ["[TOOLS]\n"]
            for schema in segments.tool_schemas:
                if isinstance(schema, dict) and schema.get('name') in used_tool_names:
                    name = schema.get('name', 'unknown')
                    desc = schema.get('description', '')[:80]
                    schema_lines.append(f"- {name}: {desc}\n")

            minimal_schema = "".join(schema_lines)
            schema_budget = min(300, recency_budget // 3)
            minimal_schema = truncate_to_tokens(minimal_schema, schema_budget)
            parts.append(minimal_schema)
            recency_budget -= count_tokens(minimal_schema)

        # Recent context
        recency_parts = []
        if segments.tool_traces:
            recency_parts.append(segments.render_tool_traces(last_k=2))
        if segments.history:
            recency_parts.append(segments.render_history(last_k=3))

        recency_text = keep_last_k_tokens("\n".join(recency_parts), recency_budget)
        if recency_text.strip():
            parts.append(recency_text)

        parts.append("\nAnswer:")

        prompt = truncate_to_tokens("".join(parts), budget_tokens)

        if return_metadata:
            metadata = self._compute_metadata(segments, prompt, budget_tokens)
            return prompt, metadata

        return prompt


def get_tool_policies(
    use_llm_processing: bool = False,
    llm_backend: Optional[any] = None,
) -> Dict[str, SegmentPolicy]:
    """
    Get tool-specific policies (T3-T6) for ToolBench.

    Policies:
    - T3: Tool-schema pinning (used tools only)
    - T4: Last-N tool outputs (minimal schemas)
    - T5: Tool-trace summarization (compression)
    - T6: Tool-state ledger (KEY differentiator)

    Note: T1 (recency) and T2 (fixed allocation) come from base.py

    Args:
        use_llm_processing: Enable LLM-based processing (compression, extraction)
        llm_backend: LLM backend for processing

    Returns:
        Dict mapping policy names to policy instances
    """
    policies = {
        "T3_schema_pinned": T3_ToolSchemaPinned(),
        "T4_last_n_outputs": T4_LastNToolOutputs(),
    }

    # T5 with LLM trace compression
    if use_llm_processing and llm_backend is not None:
        policies["T5_trace_compress"] = T5_ToolTraceCompression(
            use_llm_compression=True,
            llm_backend=llm_backend,
        )
    else:
        policies["T5_trace_compress"] = T5_ToolTraceCompression()

    # T6 with LLM state extraction
    if use_llm_processing and llm_backend is not None:
        policies["T6_state_ledger"] = T6_ToolStateLedger(
            use_llm_extraction=True,
            llm_backend=llm_backend,
        )
    else:
        policies["T6_state_ledger"] = T6_ToolStateLedger()

    return policies
