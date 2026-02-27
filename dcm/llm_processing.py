"""
LLM-based text processing: summarization, entity/state/constraint extraction.

Wraps an LLM backend with prompt templates, JSON parsing, retry logic for
throttling errors, and automatic fallback to regex-based methods.

Usage:
    from dcm.llm_processing import LLMProcessor
    from dcm.llm import get_backend

    llm = get_backend("bedrock", model="claude-sonnet-4.5")
    processor = LLMProcessor(llm)

    summary = processor.summarize(text, max_tokens=200)
    entities = processor.extract_entities(text, top_k=30)
    state = processor.extract_state(tool_output)
    constraints = processor.extract_constraints(conversation)
"""

import json
import re
import time
from typing import Any, Callable, Dict, List, Optional

from .segments import (
    extract_entities as _regex_entities,
    extract_state_variables as _regex_state,
    extract_constraints as _regex_constraints,
)
from .tokenizer import truncate_to_tokens


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_PROMPTS = {
    "summarize": (
        "Summarize the following text concisely, preserving key facts, entities, "
        "numbers, and relationships. Keep under {max_tokens} tokens.\n\n"
        "Text:\n{text}\n\nSummary:"
    ),
    "summarize_qa": (
        "Summarize the following evidence for question answering. "
        "Preserve all named entities, dates, numbers, and factual relationships. "
        "Keep under {max_tokens} tokens.\n\n"
        "Evidence:\n{text}\n\nConcise summary:"
    ),
    "summarize_tool": (
        "Summarize the following tool execution history. "
        "Preserve: tool names, key parameters, results, errors, and state changes. "
        "Keep under {max_tokens} tokens.\n\n"
        "Tool History:\n{text}\n\nSummary:"
    ),
    "extract_entities": (
        "Extract key entities from the following text.\n\n"
        "Focus on: named entities (people, places, organizations), dates, "
        "numbers, technical terms, IDs, and quoted strings.\n\n"
        'Return a JSON list of up to {top_k} entities: ["entity1", "entity2", ...]\n\n'
        "Text:\n{text}\n\nEntities (JSON list):"
    ),
    "extract_state": (
        "Extract key-value pairs representing state from the following text.\n\n"
        "Focus on: parameter assignments, JSON structures, IDs, URLs, file paths, "
        "status indicators.\n\n"
        "Return a JSON object.\n\n"
        "Text:\n{text}\n\nState variables (JSON object):"
    ),
    "extract_constraints": (
        "Extract constraints, requirements, and preferences from the following text.\n\n"
        "Focus on: must/should statements, preferences, negations, configuration rules.\n\n"
        "Return a JSON list of constraint strings.\n\n"
        "Text:\n{text}\n\nConstraints (JSON list):"
    ),
}


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _parse_json(response: str, expected_type: type) -> Any:
    """Extract and parse JSON from an LLM response (handles code blocks)."""
    if not response or not response.strip():
        raise ValueError("Empty LLM response")

    text = response.strip()

    # Strip markdown code fences
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        text = m.group(1).strip()

    # If still not starting with [ or {, try to find one
    if not text.startswith(("[", "{")):
        m = re.search(r"(\[.*?\]|\{.*?\})", text, re.DOTALL)
        if m:
            text = m.group(1)
        else:
            raise ValueError(f"No JSON found in response: {text[:120]}...")

    parsed = json.loads(text)
    if not isinstance(parsed, expected_type):
        raise ValueError(f"Expected {expected_type.__name__}, got {type(parsed).__name__}")
    return parsed


# ---------------------------------------------------------------------------
# LLMProcessor
# ---------------------------------------------------------------------------

class LLMProcessor:
    """
    LLM-based text processing with retry logic and regex fallback.

    Provides summarization, entity extraction, state extraction, and
    constraint extraction. All methods automatically retry on throttling
    errors and fall back to regex-based heuristics when the LLM is
    unavailable or fails.
    """

    def __init__(
        self,
        llm_backend: Any,
        fallback_to_regex: bool = True,
        max_processing_tokens: int = 300,
        input_truncation_limit: int = 5000,
        max_retries: int = 5,
        retry_delay: float = 1.0,
    ):
        """
        Args:
            llm_backend: Any object with a `.generate(prompt, **kwargs) -> str` method.
            fallback_to_regex: Use regex heuristics when the LLM fails.
            max_processing_tokens: Max tokens for the LLM response.
            input_truncation_limit: Truncate input text beyond this many chars.
            max_retries: Retries on throttling / rate-limit errors.
            retry_delay: Initial backoff delay in seconds (doubles each retry).
        """
        self.llm = llm_backend
        self.fallback_to_regex = fallback_to_regex
        self.max_processing_tokens = max_processing_tokens
        self.input_truncation_limit = input_truncation_limit
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.stats: Dict[str, int] = {"llm_calls": 0, "fallbacks": 0, "retries": 0}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_throttle(exc: Exception) -> bool:
        s = str(exc).lower()
        return any(k in s for k in ("throttl", "rate limit", "429", "too many", "quota", "capacity"))

    def _call_llm(
        self,
        prompt: str,
        parser: Callable[[str], Any],
        fallback: Optional[Callable[[], Any]] = None,
    ) -> Any:
        """Call the LLM with retries, parse the output, fall back on failure."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self.llm.generate(prompt, max_new_tokens=self.max_processing_tokens, temperature=0.0)
                result = parser(raw)
                self.stats["llm_calls"] += 1
                return result
            except Exception as e:
                last_exc = e
                if self._is_throttle(e) and attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** attempt)
                    self.stats["retries"] += 1
                    time.sleep(delay)
                    continue
                break

        # Fallback
        if fallback and self.fallback_to_regex:
            self.stats["fallbacks"] += 1
            return fallback()
        raise last_exc  # type: ignore[misc]

    def _truncate(self, text: str) -> str:
        if len(text) > self.input_truncation_limit:
            return text[: self.input_truncation_limit] + "..."
        return text

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize(self, text: str, max_tokens: int = 200, style: str = "summarize") -> str:
        """
        Summarize *text*. *style* selects the prompt template
        (``"summarize"``, ``"summarize_qa"``, ``"summarize_tool"``).
        """
        key = style if style in _PROMPTS else "summarize"
        prompt = _PROMPTS[key].format(text=self._truncate(text), max_tokens=max_tokens)

        def _extractive_fallback() -> str:
            target = max_tokens * 4
            if len(text) <= target:
                return text
            return text[: int(target * 0.6)] + "\n...\n" + text[-int(target * 0.4) :]

        summary = self._call_llm(prompt, str.strip, _extractive_fallback)
        return truncate_to_tokens(summary, max_tokens)

    def extract_entities(self, text: str, top_k: int = 30) -> List[str]:
        """Extract up to *top_k* named entities / key terms."""
        prompt = _PROMPTS["extract_entities"].format(text=self._truncate(text), top_k=top_k)

        def _parse(resp: str) -> List[str]:
            items = _parse_json(resp, list)
            return [str(x.get("entity", x) if isinstance(x, dict) else x) for x in items[:top_k]]

        return self._call_llm(prompt, _parse, lambda: _regex_entities(text, top_k))

    def extract_state(self, text: str) -> Dict[str, str]:
        """Extract key-value state variables."""
        prompt = _PROMPTS["extract_state"].format(text=self._truncate(text))

        def _parse(resp: str) -> Dict[str, str]:
            return {k: str(v) for k, v in _parse_json(resp, dict).items()}

        return self._call_llm(prompt, _parse, lambda: _regex_state(text))

    def extract_constraints(self, text: str) -> List[str]:
        """Extract constraint / requirement statements."""
        prompt = _PROMPTS["extract_constraints"].format(text=self._truncate(text))

        def _parse(resp: str) -> List[str]:
            return [str(x) for x in _parse_json(resp, list)]

        return self._call_llm(prompt, _parse, lambda: _regex_constraints(text))
