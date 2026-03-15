"""Token counting utilities with multiple backend support."""

from typing import Optional, Callable
from functools import lru_cache


class TokenCounter:
    """Flexible token counter supporting multiple tokenization backends."""

    def __init__(self, backend: str = "auto", model_name: Optional[str] = None):
        """
        Initialize token counter.

        Args:
            backend: One of "tiktoken", "transformers", "char", or "auto"
                     "auto" tries tiktoken -> transformers -> char fallback
            model_name: Model name for transformers backend (e.g., "meta-llama/Llama-3.1-8B-Instruct")
                        If None, uses "gpt2" as fallback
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

            # Use provided model_name or fallback to gpt2
            model_for_tokenizer = self.model_name or "gpt2"

            tok = AutoTokenizer.from_pretrained(model_for_tokenizer, use_fast=True)
            self._count_fn = lambda text: len(tok.encode(text))
            self.backend = "transformers"
            return True
        except Exception:
            # If model_name fails, try gpt2 as ultimate fallback
            if self.model_name and self.model_name != "gpt2":
                try:
                    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
                    self._count_fn = lambda text: len(tok.encode(text))
                    self.backend = "transformers"
                    return True
                except Exception:
                    pass
            return False

    def _use_char_fallback(self):
        # Rough estimate: ~4 characters per token for English
        self._count_fn = lambda text: max(1, len(text) // 4)
        self.backend = "char"

    def count(self, text: str) -> int:
        """Count tokens in text."""
        return self._count_fn(text)

    def __call__(self, text: str) -> int:
        """Shorthand for count()."""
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

    # Binary search for max prefix that fits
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

    # Binary search for min suffix that fits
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


def count_tokens_with_chat_template(
    text: str,
    tokenizer=None,
    include_template_overhead: bool = True,
    template_overhead_estimate: int = 30,
) -> int:
    """
    Count tokens including chat template overhead.

    Args:
        text: Raw prompt text
        tokenizer: Optional tokenizer (HuggingFace tokenizer with apply_chat_template)
        include_template_overhead: Whether to add template overhead estimate
        template_overhead_estimate: Estimated tokens added by chat template (default: 30)

    Returns:
        Token count including template overhead

    Note:
        Chat templates typically add 20-50 tokens depending on the format:
        - ChatML: ~25 tokens (<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n)
        - Llama-3: ~35 tokens (<|begin_of_text|><|start_header_id|>user<|end_header_id|>...)
        - Mistral: ~20 tokens ([INST] ... [/INST])
    """
    base_count = count_tokens(text)

    if not include_template_overhead:
        return base_count

    # If tokenizer with apply_chat_template is provided, get accurate count
    if tokenizer and hasattr(tokenizer, 'apply_chat_template') and hasattr(tokenizer, 'encode'):
        try:
            messages = [{"role": "user", "content": text}]
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            actual_count = len(tokenizer.encode(formatted))
            return actual_count
        except Exception:
            # Fall back to estimate
            pass

    # Otherwise use estimate
    return base_count + template_overhead_estimate


def estimate_chat_template_overhead(template_type: str = "chatml") -> int:
    """
    Estimate token overhead for different chat template types.

    Args:
        template_type: Type of chat template (chatml, llama3, mistral, etc.)

    Returns:
        Estimated token overhead
    """
    overheads = {
        "chatml": 25,      # <|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n
        "llama2": 30,      # [INST] [/INST]  (with special tokens)
        "llama3": 35,      # <|begin_of_text|><|start_header_id|>...<|eot_id|>
        "mistral": 20,     # [INST] [/INST]
        "openchat": 15,    # GPT4 User: ... <|end_of_turn|>GPT4 Assistant:
        "alpaca": 40,      # Below is an instruction... ### Instruction: ### Response:
        "vicuna": 30,      # USER: ... ASSISTANT:
        "default": 30,     # Conservative estimate
    }
    return overheads.get(template_type.lower(), overheads["default"])
