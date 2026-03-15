"""
LLM-based processing utilities for context management policies.

Provides entity extraction, summarization, state extraction, and constraint
extraction via LLM calls, with retry logic and regex-based fallbacks.
"""

import re
import time
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)


class LLMProcessor:
    """Wraps an LLM backend for extraction and summarization tasks."""

    def __init__(
        self,
        llm_backend,
        fallback_to_regex: bool = True,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        max_processing_tokens: int = 500,
    ):
        self.llm = llm_backend
        self.fallback_to_regex = fallback_to_regex
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.max_processing_tokens = max_processing_tokens

    def _call_llm(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Call the LLM with retry logic."""
        tokens = max_tokens or self.max_processing_tokens
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return self.llm.generate(prompt, max_new_tokens=tokens)
            except Exception as e:
                last_error = e
                logger.warning(f"LLM call failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
        raise last_error

    # -- Entity extraction --

    def extract_entities(self, text: str, top_k: int = 20) -> List[str]:
        """Extract named entities from text using LLM."""
        prompt = (
            f"Extract the {top_k} most important named entities (people, places, "
            f"organizations, dates, numbers) from the following text. "
            f"Return ONLY a comma-separated list of entities, nothing else.\n\n"
            f"Text: {text[:3000]}\n\nEntities:"
        )
        try:
            response = self._call_llm(prompt)
            entities = [e.strip() for e in response.split(",") if e.strip()]
            return entities[:top_k]
        except Exception as e:
            logger.warning(f"LLM entity extraction failed: {e}")
            if self.fallback_to_regex:
                return self._regex_extract_entities(text, top_k)
            return []

    def _regex_extract_entities(self, text: str, top_k: int = 20) -> List[str]:
        """Fallback regex-based entity extraction."""
        from .segments import extract_entities
        return extract_entities(text, top_k=top_k)

    # -- Summarization --

    def summarize(self, text: str, max_tokens: int = 200) -> str:
        """General-purpose text summarization."""
        prompt = (
            f"Summarize the following text concisely, preserving all key facts "
            f"and named entities. Keep the summary under {max_tokens} words.\n\n"
            f"Text: {text[:5000]}\n\nSummary:"
        )
        try:
            return self._call_llm(prompt, max_tokens=max_tokens).strip()
        except Exception as e:
            logger.warning(f"LLM summarization failed: {e}")
            if self.fallback_to_regex:
                return self._extractive_summarize(text, max_tokens)
            return text[:max_tokens * 4]

    def summarize_qa(self, passage: str, max_tokens: int = 150) -> str:
        """Summarize a QA evidence passage, preserving answer-relevant facts."""
        prompt = (
            f"Summarize this evidence passage for question answering. "
            f"Preserve all factual claims, named entities, dates, and relationships. "
            f"Be concise. Keep under {max_tokens} words.\n\n"
            f"Passage: {passage[:5000]}\n\nSummary:"
        )
        try:
            return self._call_llm(prompt, max_tokens=max_tokens).strip()
        except Exception as e:
            logger.warning(f"LLM QA summarization failed: {e}")
            if self.fallback_to_regex:
                return self._extractive_summarize(passage, max_tokens)
            return passage[:max_tokens * 4]

    def summarize_tool_trace(self, trace_text: str, max_tokens: int = 100) -> str:
        """Summarize a tool call trace, preserving action/result pairs."""
        prompt = (
            f"Summarize this tool call trace concisely. "
            f"Preserve the tool name, key arguments, and important results. "
            f"Omit verbose JSON output. Keep under {max_tokens} words.\n\n"
            f"Trace: {trace_text[:5000]}\n\nSummary:"
        )
        try:
            return self._call_llm(prompt, max_tokens=max_tokens).strip()
        except Exception as e:
            logger.warning(f"LLM trace summarization failed: {e}")
            if self.fallback_to_regex:
                return self._extractive_summarize(trace_text, max_tokens)
            return trace_text[:max_tokens * 4]

    def _extractive_summarize(self, text: str, max_tokens: int) -> str:
        """Fallback extractive summarization — keep first N sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        result = []
        word_count = 0
        for sent in sentences:
            words = sent.split()
            if word_count + len(words) > max_tokens:
                break
            result.append(sent)
            word_count += len(words)
        return " ".join(result) if result else text[:max_tokens * 4]

    # -- State extraction --

    def extract_state(self, text: str) -> dict:
        """Extract state variables (key-value pairs) from text using LLM."""
        prompt = (
            "Extract all important state variables as key-value pairs from the "
            "following text. Return one per line in the format 'key: value'.\n\n"
            f"Text: {text[:3000]}\n\nState variables:"
        )
        try:
            response = self._call_llm(prompt)
            state = {}
            for line in response.strip().split("\n"):
                if ":" in line:
                    key, _, value = line.partition(":")
                    key = key.strip().strip("-").strip()
                    value = value.strip()
                    if key and value:
                        state[key] = value
            return state
        except Exception as e:
            logger.warning(f"LLM state extraction failed: {e}")
            if self.fallback_to_regex:
                from .segments import extract_state_variables
                return extract_state_variables(text)
            return {}

    # -- Constraint extraction --

    def extract_constraints(self, text: str) -> List[str]:
        """Extract constraints or requirements from text using LLM."""
        prompt = (
            "Extract all constraints, requirements, and rules from the following "
            "text. Return one constraint per line.\n\n"
            f"Text: {text[:3000]}\n\nConstraints:"
        )
        try:
            response = self._call_llm(prompt)
            constraints = [
                line.strip().lstrip("-").lstrip("0123456789.").strip()
                for line in response.strip().split("\n")
                if line.strip()
            ]
            return constraints
        except Exception as e:
            logger.warning(f"LLM constraint extraction failed: {e}")
            if self.fallback_to_regex:
                from .segments import extract_constraints
                return extract_constraints(text)
            return []
