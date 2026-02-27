"""Base classes for LLM backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    max_new_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    stop_sequences: List[str] = field(default_factory=list)
    do_sample: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "stop_sequences": self.stop_sequences,
            "do_sample": self.do_sample,
        }


class LLMBackend(ABC):
    """Abstract base class for LLM generation backends."""

    name: str = "base"

    def __init__(self, config: Optional[GenerationConfig] = None):
        self.config = config or GenerationConfig()

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generate text completion for prompt.

        Args:
            prompt: Input prompt string
            **kwargs: Override generation config parameters

        Returns:
            Generated text (response only, not including prompt)
        """
        pass

    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """
        Generate completions for multiple prompts.

        Default implementation calls generate() sequentially.
        Subclasses may override for batched inference.
        """
        return [self.generate(p, **kwargs) for p in prompts]

    def extract_answer(self, text: str) -> str:
        """
        Extract answer from generated text.

        Handles various model output formats:
        - Direct answer
        - "Answer: X" format
        - "The answer is X" format
        - Verbose explanations followed by answer
        """
        import re

        text = text.strip()

        # Pattern 1: Explicit "Answer:" marker
        if "Answer:" in text:
            answer = text.split("Answer:")[-1].strip()
            # Take first line/sentence after marker
            answer = answer.split("\n")[0].strip()
            answer = re.split(r'(?<=[.!?])\s', answer)[0].strip()
            if answer:
                return re.sub(r'[.!?]+$', '', answer).strip()

        # Pattern 2: "The answer is X" or "The answer: X"
        match = re.search(r"(?:the\s+)?answer(?:\s+is)?[:\s]+(.+?)(?:\.|$)", text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            if answer and len(answer) < 200:
                return answer

        # Pattern 3: Final sentence after "Therefore," or "So,"
        match = re.search(r"(?:Therefore|Thus|So|Hence)[,:]?\s*(.+?)(?:\.|$)", text, re.IGNORECASE)
        if match:
            answer = match.group(1).strip()
            if answer and len(answer) < 200:
                return answer

        # Pattern 4: Text in quotes (likely the answer)
        quotes = re.findall(r'"([^"]{2,100})"', text)
        if quotes:
            return quotes[-1]  # Usually the final quoted text is the answer

        # Pattern 5: Last sentence if text is short
        sentences = re.split(r'(?<=[.!?])\s+', text)
        if sentences:
            last = sentences[-1].strip()
            # Remove trailing punctuation for cleaner matching
            last = re.sub(r'[.!?]+$', '', last).strip()
            if last and len(last) < 200:
                return last

        # Fallback: first line, truncated
        first_line = text.split("\n")[0].strip()
        if len(first_line) > 200:
            first_line = first_line[:200]
        return re.sub(r'[.!?]+$', '', first_line).strip()

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"


class DummyBackend(LLMBackend):
    """Dummy backend for testing (returns fixed response)."""

    name = "dummy"

    def __init__(self, response: str = "DUMMY_ANSWER", config: Optional[GenerationConfig] = None):
        super().__init__(config)
        self.response = response

    def generate(self, prompt: str, **kwargs) -> str:
        return self.response
