"""
Context Segments: The building blocks of prompts.

Every prompt is constructed from a subset/compression of these segments:
- S: System + developer instructions (always pinned)
- U: User query / current turn (always pinned)
- H: Chat history (prior turns)
- E: Evidence (retrieved docs/passages)
- T: Tool traces (calls + outputs + schemas)
- M: Memory block (summary / extracted facts)
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from collections import Counter

from .tokenizer import count_tokens, truncate_to_tokens


@dataclass
class RenderingMetadata:
    """
    Metadata about prompt rendering by a policy.

    Tracks original vs rendered sizes to analyze policy behavior,
    information loss, and truncation patterns.
    """
    policy_name: str
    budget_tokens: int

    # Original sizes (before policy application)
    original_system_tokens: int = 0
    original_user_query_tokens: int = 0
    original_evidence_tokens: int = 0
    original_history_tokens: int = 0
    original_tool_tokens: int = 0
    original_memory_tokens: int = 0
    original_total_tokens: int = 0

    # Rendered sizes (after policy application)
    rendered_system_tokens: int = 0
    rendered_user_query_tokens: int = 0
    rendered_evidence_tokens: int = 0
    rendered_history_tokens: int = 0
    rendered_tool_tokens: int = 0
    rendered_memory_tokens: int = 0
    rendered_total_tokens: int = 0

    # Truncation ratios (rendered / original)
    evidence_kept_ratio: float = 1.0
    history_kept_ratio: float = 1.0
    tool_kept_ratio: float = 1.0
    memory_kept_ratio: float = 1.0
    total_kept_ratio: float = 1.0

    # Additional metadata
    budget_used_ratio: float = 0.0  # rendered / budget
    budget_overflow: int = 0  # max(0, rendered - budget)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "policy_name": self.policy_name,
            "budget_tokens": self.budget_tokens,
            "original": {
                "system": self.original_system_tokens,
                "user_query": self.original_user_query_tokens,
                "evidence": self.original_evidence_tokens,
                "history": self.original_history_tokens,
                "tool": self.original_tool_tokens,
                "memory": self.original_memory_tokens,
                "total": self.original_total_tokens,
            },
            "rendered": {
                "system": self.rendered_system_tokens,
                "user_query": self.rendered_user_query_tokens,
                "evidence": self.rendered_evidence_tokens,
                "history": self.rendered_history_tokens,
                "tool": self.rendered_tool_tokens,
                "memory": self.rendered_memory_tokens,
                "total": self.rendered_total_tokens,
            },
            "kept_ratios": {
                "evidence": self.evidence_kept_ratio,
                "history": self.history_kept_ratio,
                "tool": self.tool_kept_ratio,
                "memory": self.memory_kept_ratio,
                "total": self.total_kept_ratio,
            },
            "budget_used_ratio": self.budget_used_ratio,
            "budget_overflow": self.budget_overflow,
        }


@dataclass
class ToolCall:
    """Represents a single tool/function call."""
    name: str
    arguments: Dict[str, Any]
    result: Any = None
    error: Optional[str] = None

    def to_compact(self) -> str:
        """Compact representation for compression."""
        args_str = ", ".join(f"{k}={repr(v)[:50]}" for k, v in self.arguments.items())
        result_str = str(self.result)[:200] if self.result else "null"
        if self.error:
            return f"{self.name}({args_str}) -> ERROR: {self.error[:100]}"
        return f"{self.name}({args_str}) -> {result_str}"

    def to_verbose(self) -> str:
        """Verbose representation with full details."""
        lines = [f"Tool: {self.name}"]
        lines.append(f"Arguments: {json.dumps(self.arguments, indent=2)}")
        if self.error:
            lines.append(f"Error: {self.error}")
        elif self.result is not None:
            result_str = json.dumps(self.result, indent=2) if isinstance(self.result, (dict, list)) else str(self.result)
            lines.append(f"Result: {result_str}")
        return "\n".join(lines)


@dataclass
class ChatTurn:
    """Represents a single conversation turn."""
    role: str  # "user", "assistant", "system"
    content: str
    turn_id: Optional[int] = None
    timestamp: Optional[str] = None

    def to_string(self) -> str:
        return f"[{self.role.upper()}]: {self.content}"


@dataclass
class EvidenceChunk:
    """Represents a chunk of retrieved evidence."""
    text: str
    source: Optional[str] = None
    score: Optional[float] = None
    chunk_id: Optional[int] = None

    def to_string(self) -> str:
        if self.source:
            return f"[{self.source}] {self.text}"
        return self.text


@dataclass
class ContextSegments:
    """
    Container for all context segments.

    Segments:
    - system (S): System instructions, always pinned
    - user_query (U): Current user query, always pinned
    - history (H): List of prior chat turns
    - evidence (E): List of evidence chunks
    - tool_traces (T): List of tool calls with results
    - tool_schemas (T): Tool/function definitions
    - memory (M): Extracted facts, constraints, summaries
    """
    # Pinned segments (always included)
    system: str = ""
    user_query: str = ""

    # Variable segments
    history: List[ChatTurn] = field(default_factory=list)
    evidence: List[EvidenceChunk] = field(default_factory=list)
    tool_traces: List[ToolCall] = field(default_factory=list)
    tool_schemas: List[Dict[str, Any]] = field(default_factory=list)
    memory: List[str] = field(default_factory=list)

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_pinned_tokens(self) -> int:
        """Count tokens in always-pinned segments (S + U)."""
        return count_tokens(self.system) + count_tokens(self.user_query)

    def get_history_tokens(self) -> int:
        """Count tokens in chat history."""
        return sum(count_tokens(t.to_string()) for t in self.history)

    def get_evidence_tokens(self) -> int:
        """Count tokens in evidence."""
        return sum(count_tokens(e.to_string()) for e in self.evidence)

    def get_tool_tokens(self) -> int:
        """Count tokens in tool traces + schemas."""
        trace_tokens = sum(count_tokens(t.to_verbose()) for t in self.tool_traces)
        schema_tokens = sum(count_tokens(json.dumps(s)) for s in self.tool_schemas)
        return trace_tokens + schema_tokens

    def get_memory_tokens(self) -> int:
        """Count tokens in memory block."""
        return sum(count_tokens(m) for m in self.memory)

    def total_tokens(self) -> int:
        """Total tokens across all segments."""
        return (
            self.get_pinned_tokens() +
            self.get_history_tokens() +
            self.get_evidence_tokens() +
            self.get_tool_tokens() +
            self.get_memory_tokens()
        )

    def render_system(self) -> str:
        """Render system segment."""
        if not self.system:
            return ""
        return f"[SYSTEM]\n{self.system}\n"

    def render_user_query(self) -> str:
        """Render user query segment."""
        return f"[USER QUERY]\n{self.user_query}\n"

    def render_history(self, last_k: Optional[int] = None) -> str:
        """Render chat history."""
        turns = self.history[-last_k:] if last_k else self.history
        if not turns:
            return ""
        lines = ["[HISTORY]"]
        for turn in turns:
            lines.append(turn.to_string())
        return "\n".join(lines) + "\n"

    def render_evidence(self, chunks: Optional[List[EvidenceChunk]] = None) -> str:
        """Render evidence chunks."""
        chunks = chunks if chunks is not None else self.evidence
        if not chunks:
            return ""
        lines = ["[EVIDENCE]"]
        for i, chunk in enumerate(chunks):
            lines.append(f"[{i+1}] {chunk.to_string()}")
        return "\n".join(lines) + "\n"

    def render_tool_schemas(self) -> str:
        """Render tool schemas."""
        if not self.tool_schemas:
            return ""
        lines = ["[TOOLS]"]
        for schema in self.tool_schemas:
            lines.append(json.dumps(schema, indent=2))
        return "\n".join(lines) + "\n"

    def render_tool_traces(self, last_k: Optional[int] = None, compact: bool = False) -> str:
        """Render tool call traces."""
        traces = self.tool_traces[-last_k:] if last_k else self.tool_traces
        if not traces:
            return ""
        lines = ["[TOOL TRACE]"]
        for trace in traces:
            if compact:
                lines.append(trace.to_compact())
            else:
                lines.append(trace.to_verbose())
                lines.append("---")
        return "\n".join(lines) + "\n"

    def render_memory(self) -> str:
        """Render memory block."""
        if not self.memory:
            return ""
        lines = ["[MEMORY]"]
        lines.extend(self.memory)
        return "\n".join(lines) + "\n"


def compute_rendering_metadata(
    policy_name: str,
    segments: "ContextSegments",
    rendered_prompt: str,
    budget_tokens: int,
) -> RenderingMetadata:
    """
    Compute rendering metadata from segments and rendered prompt.

    Args:
        policy_name: Name of the policy that rendered the prompt
        segments: Original context segments
        rendered_prompt: Final rendered prompt string
        budget_tokens: Token budget constraint

    Returns:
        RenderingMetadata with all fields computed
    """
    # Original sizes
    orig_system = count_tokens(segments.system) if segments.system else 0
    orig_user_query = count_tokens(segments.user_query) if segments.user_query else 0
    orig_evidence = segments.get_evidence_tokens()
    orig_history = segments.get_history_tokens()
    orig_tool = segments.get_tool_tokens()
    orig_memory = segments.get_memory_tokens()
    orig_total = orig_system + orig_user_query + orig_evidence + orig_history + orig_tool + orig_memory

    # Rendered sizes (approximate by checking what's in rendered prompt)
    rendered_total = count_tokens(rendered_prompt)

    # Try to parse rendered prompt sections
    rendered_system = 0
    rendered_user_query = 0
    rendered_evidence = 0
    rendered_history = 0
    rendered_tool = 0
    rendered_memory = 0

    if "[SYSTEM]" in rendered_prompt:
        system_section = rendered_prompt.split("[SYSTEM]")[1].split("[")[0]
        rendered_system = count_tokens(system_section)

    if "[USER QUERY]" in rendered_prompt:
        user_section = rendered_prompt.split("[USER QUERY]")[1].split("[")[0]
        rendered_user_query = count_tokens(user_section)

    if "[EVIDENCE]" in rendered_prompt:
        evidence_section = rendered_prompt.split("[EVIDENCE]")[1].split("[")[0] if "[EVIDENCE]" in rendered_prompt else ""
        rendered_evidence = count_tokens(evidence_section)

    if "[HISTORY]" in rendered_prompt:
        history_section = rendered_prompt.split("[HISTORY]")[1].split("[")[0] if "[HISTORY]" in rendered_prompt else ""
        rendered_history = count_tokens(history_section)

    if "[TOOL" in rendered_prompt:  # Matches [TOOL HISTORY] or [AVAILABLE TOOLS]
        tool_start = rendered_prompt.find("[TOOL")
        if tool_start != -1:
            tool_section = rendered_prompt[tool_start:].split("\n[")[0]
            rendered_tool = count_tokens(tool_section)

    if "[MEMORY" in rendered_prompt:
        memory_section = rendered_prompt.split("[MEMORY")[1].split("[")[0] if "[MEMORY" in rendered_prompt else ""
        rendered_memory = count_tokens(memory_section)

    # Compute ratios
    evidence_ratio = rendered_evidence / orig_evidence if orig_evidence > 0 else 1.0
    history_ratio = rendered_history / orig_history if orig_history > 0 else 1.0
    tool_ratio = rendered_tool / orig_tool if orig_tool > 0 else 1.0
    memory_ratio = rendered_memory / orig_memory if orig_memory > 0 else 1.0
    total_ratio = rendered_total / orig_total if orig_total > 0 else 1.0

    budget_used_ratio = rendered_total / budget_tokens if budget_tokens > 0 else 0.0
    budget_overflow = max(0, rendered_total - budget_tokens)

    return RenderingMetadata(
        policy_name=policy_name,
        budget_tokens=budget_tokens,
        original_system_tokens=orig_system,
        original_user_query_tokens=orig_user_query,
        original_evidence_tokens=orig_evidence,
        original_history_tokens=orig_history,
        original_tool_tokens=orig_tool,
        original_memory_tokens=orig_memory,
        original_total_tokens=orig_total,
        rendered_system_tokens=rendered_system,
        rendered_user_query_tokens=rendered_user_query,
        rendered_evidence_tokens=rendered_evidence,
        rendered_history_tokens=rendered_history,
        rendered_tool_tokens=rendered_tool,
        rendered_memory_tokens=rendered_memory,
        rendered_total_tokens=rendered_total,
        evidence_kept_ratio=evidence_ratio,
        history_kept_ratio=history_ratio,
        tool_kept_ratio=tool_ratio,
        memory_kept_ratio=memory_ratio,
        total_kept_ratio=total_ratio,
        budget_used_ratio=budget_used_ratio,
        budget_overflow=budget_overflow,
    )


def extract_entities(text: str, top_k: int = 30) -> List[str]:
    """
    Extract entity-like spans from text.

    Targets: capitalized names, dates, numbers, quoted strings, IDs.
    """
    entities = []

    # Capitalized sequences (names, places)
    caps = re.findall(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text)
    entities.extend(caps)

    # Years and significant numbers
    years = re.findall(r"\b(1[89]\d{2}|20[0-2]\d)\b", text)
    entities.extend(years)

    # Large numbers (quantities)
    numbers = re.findall(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b", text)
    entities.extend(numbers)

    # Quoted strings
    quoted = re.findall(r'"([^"]{3,50})"', text)
    entities.extend(quoted)

    # IDs, URLs, file paths (common in tool outputs)
    ids = re.findall(r"\b[a-zA-Z0-9_-]{8,}\b", text)
    entities.extend([i for i in ids if not i.isdigit()])

    # Count and return top-k
    cnt = Counter(entities)
    return [e for e, _ in cnt.most_common(top_k)]


def extract_state_variables(text: str) -> Dict[str, str]:
    """
    Extract key-value pairs that look like state variables.

    Targets: JSON keys, parameter assignments, IDs.
    """
    state = {}

    # JSON-like key-value pairs
    json_kvs = re.findall(r'"(\w+)":\s*"?([^",}\]]+)"?', text)
    for k, v in json_kvs:
        state[k] = v.strip()

    # Assignment patterns (key = value, key: value)
    assigns = re.findall(r"(\w+)\s*[=:]\s*([^\s,;]+)", text)
    for k, v in assigns:
        if k not in state and len(v) < 100:
            state[k] = v

    return state


def extract_constraints(text: str) -> List[str]:
    """
    Extract constraint-like statements from text.

    Targets: requirements, preferences, decisions, rules.
    """
    constraints = []

    # Patterns that indicate constraints
    patterns = [
        r"(?:must|should|need to|have to|require)[^.!?]*[.!?]",
        r"(?:prefer|want|like)[^.!?]*[.!?]",
        r"(?:don't|do not|never|always)[^.!?]*[.!?]",
        r"(?:use|set|configure)[^.!?]*to[^.!?]*[.!?]",
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        constraints.extend(matches)

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for c in constraints:
        c_norm = c.strip().lower()
        if c_norm not in seen:
            seen.add(c_norm)
            unique.append(c.strip())

    return unique[:20]  # Cap at 20 constraints


QA_SYSTEM_PROMPT = """You are a question answering assistant. Given the context and question, provide a concise, direct answer.

IMPORTANT: Give ONLY the answer, nothing else. Do not explain your reasoning.
- For factual questions: give the specific fact (name, date, number, place)
- For yes/no questions: answer "yes" or "no"
- Keep answers short (1-5 words when possible)

Examples:
Q: Who wrote Romeo and Juliet? A: William Shakespeare
Q: What year did WWII end? A: 1945
Q: Is Paris the capital of France? A: yes"""


def segments_from_episode(episode, scenario: str = "qa") -> ContextSegments:
    """
    Convert an Episode to ContextSegments based on scenario.

    Args:
        episode: Episode object with question, evidence, etc.
        scenario: "qa", "tool", or "memory"

    Returns:
        ContextSegments object
    """
    segments = ContextSegments(
        user_query=episode.question,
    )

    if scenario == "qa":
        # Set system prompt for QA scenario
        segments.system = QA_SYSTEM_PROMPT

        # Parse evidence into chunks
        if episode.evidence:
            chunks = []
            for i, para in enumerate(episode.evidence.split("\n\n")):
                if para.strip():
                    chunks.append(EvidenceChunk(text=para.strip(), chunk_id=i))
            segments.evidence = chunks

    elif scenario == "tool":
        # Try to parse tool traces from extra data
        if "tool_calls" in episode.extra:
            for tc in episode.extra["tool_calls"]:
                segments.tool_traces.append(ToolCall(
                    name=tc.get("name", "unknown"),
                    arguments=tc.get("arguments", {}),
                    result=tc.get("result"),
                    error=tc.get("error"),
                ))
        if "tool_schemas" in episode.extra:
            segments.tool_schemas = episode.extra["tool_schemas"]
        # Evidence can also be present
        if episode.evidence:
            segments.evidence = [EvidenceChunk(text=episode.evidence)]

    elif scenario == "memory":
        # Parse history from extra or evidence
        if "history" in episode.extra:
            for i, turn in enumerate(episode.extra["history"]):
                segments.history.append(ChatTurn(
                    role=turn.get("role", "user"),
                    content=turn.get("content", ""),
                    turn_id=i,
                ))
        elif episode.evidence:
            # Treat evidence as history
            for i, line in enumerate(episode.evidence.split("\n")):
                if line.strip():
                    # Try to parse role from line
                    if line.startswith("User:") or line.startswith("[USER]"):
                        segments.history.append(ChatTurn(role="user", content=line.split(":", 1)[-1].strip(), turn_id=i))
                    elif line.startswith("Assistant:") or line.startswith("[ASSISTANT]"):
                        segments.history.append(ChatTurn(role="assistant", content=line.split(":", 1)[-1].strip(), turn_id=i))
                    else:
                        segments.history.append(ChatTurn(role="user", content=line, turn_id=i))

    return segments
