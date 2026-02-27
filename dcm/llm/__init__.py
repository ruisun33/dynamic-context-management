"""LLM backends for text generation."""

from .base import LLMBackend, GenerationConfig, DummyBackend
from .utils import parse_prompt_sections

__all__ = [
    "LLMBackend",
    "GenerationConfig",
    "DummyBackend",
    "parse_prompt_sections",
]


def get_backend(name: str, **kwargs) -> LLMBackend:
    """
    Get an LLM backend instance.

    Args:
        name: Backend name ("vllm", "bedrock", "dummy")
        **kwargs: Backend-specific arguments (model, region_name, etc.)

    Returns:
        Configured LLMBackend instance
    """
    if name == "vllm":
        from .vllm import VLLMBackend
        return VLLMBackend(**kwargs)
    elif name == "bedrock":
        from .bedrock import BedrockBackend
        return BedrockBackend(**kwargs)
    elif name == "dummy":
        return DummyBackend(**kwargs)
    else:
        raise ValueError(f"Unknown backend: {name}. Available: vllm, bedrock, dummy")
