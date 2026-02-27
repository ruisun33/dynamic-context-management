"""Token counting utilities with multiple backend support."""

from typing import Optional, Callable


class TokenCounter:
    """Flexible token counter supporting multiple tokenization backends."""

    def __init__(self, backend: str = "auto", model_name: Optional[str] = None):
        """
        Initialize token counter.

        Args:
            backend: One of "tiktoken", "transformers", "char", or "auto"
                     "auto" tries tiktoken -> transformers -> char fallback
            model_name: Model name for transformers backend
        """
        self.backend = backend
        self.model_name = model_name
        self._count_fn: Optional[Callable[[str], int]] = None
        self._setup_backend()

    def _setup_backend(self):
        if self.backend == "auto":
            self._try_tiktoken() or self._try_transformers() or self._use_char_fallback()
        elif self.backend == "tiktoken":
            if not self._try_tiktoken():
                raise ImportError("tiktoken not available")
        elif self.backend == "transformers":
            if not self._try_transformers():
                raise ImportError("transformers not available")
        elif self.backend == "char":
            self._use_char_fallback()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _try_tiktoken(self) -> bool:
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            self._count_fn = lambda text: len(enc.encode(text))
            self.backend = "tiktoken"
            return True
        except Exception:
            return False

    def _try_transformers(self) -> bool:
        try:
            from transformers import AutoTokenizer
            model_for_tokenizer = self.model_name or "gpt2"
            tok = AutoTokenizer.from_pretrained(model_for_tokenizer, use_fast=True)
            self._count_fn = lambda text: len(tok.encode(text))
            self.backend = "transformers"
            return True
        except Exception:
            return False

    def _use_char_fallback(self):
        self._count_fn = lambda text: max(1, len(text) // 4)
        self.backend = "char"

    def count(self, text: str) -> int:
        """Count tokens in text."""
        return self._count_fn(text)

    def __call__(self, text: str) -> int:
        return self.count(text)


# Global default counter (lazy initialization)
_default_counter: Optional[TokenCounter] = None


def get_default_counter() -> TokenCounter:
    """Get or create the default token counter."""
    global _default_counter
    if _default_counter is None:
        _default_counter = TokenCounter(backend="auto")
    return _default_counter


def count_tokens(text: str) -> int:
    """Count tokens using default counter."""
    return get_default_counter().count(text)


def truncate_to_tokens(text: str, max_tokens: int, counter: Optional[TokenCounter] = None) -> str:
    """Truncate text to fit within max_tokens (from front)."""
    counter = counter or get_default_counter()
    if counter.count(text) <= max_tokens:
        return text

    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid]
        if counter.count(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def keep_last_k_tokens(text: str, k: int, counter: Optional[TokenCounter] = None) -> str:
    """Keep approximately the last k tokens of text."""
    counter = counter or get_default_counter()
    if counter.count(text) <= k:
        return text

    lo, hi = 0, len(text)
    best = text
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[mid:]
        if counter.count(candidate) <= k:
            best = candidate
            hi = mid - 1
        else:
            lo = mid + 1
    return best
