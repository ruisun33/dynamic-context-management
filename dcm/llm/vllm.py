"""vLLM backend for high-throughput local inference."""

from typing import List, Optional

from .base import LLMBackend, GenerationConfig
from .utils import parse_prompt_sections


class VLLMBackend(LLMBackend):
    """Backend for vLLM serving (high-throughput local inference)."""

    name = "vllm"

    def __init__(
        self,
        model: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = False,
        apply_chat_template: Optional[bool] = None,
        **kwargs,
    ):
        """
        Initialize vLLM backend.

        Args:
            model: Model name or path
            config: Generation configuration
            tensor_parallel_size: Number of GPUs for tensor parallelism
            gpu_memory_utilization: Fraction of GPU memory to use
            trust_remote_code: Allow custom model code
            apply_chat_template: Whether to apply chat template. If None, auto-detects from model name.
        """
        super().__init__(config)

        try:
            from vllm import LLM, SamplingParams
        except ImportError:
            raise ImportError("vllm package required. Install with: pip install vllm")

        self.model_name = model or "meta-llama/Llama-3.1-8B-Instruct"

        # Auto-detect if chat template should be applied
        if apply_chat_template is None:
            # Enable for instruct/chat models by default
            apply_chat_template = any(
                x in self.model_name.lower()
                for x in ["instruct", "chat", "it"]
            )
        self.apply_chat_template = apply_chat_template

        self.llm = LLM(
            model=self.model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
        )

        self._SamplingParams = SamplingParams

        # Load tokenizer for chat template if needed
        self.tokenizer = None
        if self.apply_chat_template:
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=trust_remote_code
                )
            except Exception as e:
                print(f"Warning: Could not load tokenizer for chat template: {e}")
                print("Falling back to raw prompt mode.")
                self.apply_chat_template = False

    def _get_sampling_params(self, **kwargs):
        """Build sampling params from config and kwargs."""
        max_tokens = kwargs.get("max_new_tokens", self.config.max_new_tokens)
        temperature = kwargs.get("temperature", self.config.temperature)
        top_p = kwargs.get("top_p", self.config.top_p)
        stop = kwargs.get("stop_sequences", self.config.stop_sequences) or None

        return self._SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )

    def _format_prompt(self, prompt: str) -> str:
        """
        Format prompt with chat template if enabled.

        Parses section markers ([SYSTEM], [HISTORY], [EVIDENCE], etc.) and
        applies the model's chat template for proper instruct formatting.

        Args:
            prompt: Raw prompt string from policy

        Returns:
            Formatted prompt ready for model
        """
        if not self.apply_chat_template or self.tokenizer is None:
            return prompt  # Raw completion mode

        # Parse structured prompt
        system_content, history_messages, user_content = parse_prompt_sections(prompt)

        # Build messages array
        messages = []
        if system_content:
            messages.append({"role": "system", "content": system_content})

        # Add history messages
        messages.extend(history_messages)

        # Add current user message
        messages.append({"role": "user", "content": user_content})

        # Apply chat template
        try:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            return formatted
        except Exception as e:
            print(f"Warning: Chat template failed: {e}. Using raw prompt.")
            return prompt

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate completion using vLLM."""
        formatted_prompt = self._format_prompt(prompt)
        sampling_params = self._get_sampling_params(**kwargs)
        outputs = self.llm.generate([formatted_prompt], sampling_params)
        return outputs[0].outputs[0].text.strip()

    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """
        Generate completions for multiple prompts (truly batched).

        vLLM efficiently batches requests for high throughput.
        """
        formatted_prompts = [self._format_prompt(p) for p in prompts]
        sampling_params = self._get_sampling_params(**kwargs)
        outputs = self.llm.generate(formatted_prompts, sampling_params)
        return [out.outputs[0].text.strip() for out in outputs]


class VLLMServerBackend(LLMBackend):
    """Backend for vLLM OpenAI-compatible server."""

    name = "vllm_server"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        config: Optional[GenerationConfig] = None,
        **kwargs,
    ):
        """
        Initialize vLLM server backend.

        Args:
            model: Model name (must match server's model)
            base_url: vLLM server URL
            api_key: API key (usually "EMPTY" for local vLLM)
            config: Generation configuration
        """
        super().__init__(config)

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        self.model = model or "default"
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate completion via vLLM server."""
        max_tokens = kwargs.get("max_new_tokens", self.config.max_new_tokens)
        temperature = kwargs.get("temperature", self.config.temperature)

        response = self.client.completions.create(
            model=self.model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        return response.choices[0].text.strip()
