"""AWS Bedrock backend for Claude models."""

import json
import logging
import time
from typing import List, Optional

logger = logging.getLogger(__name__)

from .base import LLMBackend, GenerationConfig
from .utils import parse_prompt_sections


class BedrockBackend(LLMBackend):
    """Backend for AWS Bedrock (Claude models)."""

    name = "bedrock"

    # Model ID mapping
    MODEL_IDS = {
        # opus models
        "claude-opus-4.5": "us.anthropic.claude-opus-4-5-20251101-v1:0",
        "claude-opus-4.1": "us.anthropic.claude-opus-4-1-20250805-v1:0",

        # sonnet models
        "claude-sonnet-4.5": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "claude-sonnet-4": "us.anthropic.claude-sonnet-4-20250514-v1:0",
        
        # haiku models
        "claude-haiku-4.5": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    }

    def __init__(
        self,
        model: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        region_name: str = "us-east-1",
        **kwargs,
    ):
        """
        Initialize Bedrock backend.

        Args:
            model: Model name or Bedrock model ID
            config: Generation configuration
            region_name: AWS region
        """
        super().__init__(config)

        try:
            import boto3
        except ImportError:
            raise ImportError("boto3 package required. Install with: pip install boto3")

        # Resolve model ID
        model = model or "claude-3.5-sonnet"
        if model in self.MODEL_IDS:
            self.model_id = self.MODEL_IDS[model]
        else:
            self.model_id = model  # Assume it's a full model ID

        self.client = boto3.client(
            service_name="bedrock-runtime",
            region_name=region_name,
        )

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate completion using Bedrock."""
        max_tokens = kwargs.get("max_new_tokens", self.config.max_new_tokens)
        temperature = kwargs.get("temperature", self.config.temperature)

        # Parse prompt into system, history, and user content
        system_content, history_messages, user_content = parse_prompt_sections(prompt)

        # Build messages array (history + current user message)
        messages = list(history_messages)
        messages.append({"role": "user", "content": user_content})

        # Build request body for Claude (Bedrock format)
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }

        # Add system message if present
        if system_content:
            body["system"] = system_content

        max_retries = 8
        for attempt in range(max_retries):
            try:
                response = self.client.invoke_model(
                    modelId=self.model_id,
                    body=json.dumps(body),
                    contentType="application/json",
                    accept="application/json",
                )
                response_body = json.loads(response["body"].read())
                return response_body["content"][0]["text"].strip()
            except self.client.exceptions.ThrottlingException:
                delay = min(2 ** attempt, 60)
                logger.warning(f"Throttled, retrying in {delay}s (attempt {attempt + 1})")
                time.sleep(delay)
        raise RuntimeError(f"Bedrock throttled after {max_retries} retries")

    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate completions for multiple prompts (sequential)."""
        return [self.generate(p, **kwargs) for p in prompts]
