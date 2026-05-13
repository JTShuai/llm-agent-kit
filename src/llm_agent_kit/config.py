"""
LLM Configuration
=================

Configuration schemas for LLM agents, task execution policies,
per-call overrides, and model pricing.
"""

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

# Pricing Registry. Unit: USD per 1 Million tokens.
# Format: "model_name": (Input Price, Output Price)
MODEL_COSTS: Dict[str, tuple] = {
    "gpt-4o": (2.5, 10),
    "o1": (15, 60),
    "o3-mini": (1.1, 4.4),
    "chatgpt-4o-latest": (5, 15),
    "gpt-4.1": (2, 8),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
    "o3": (4, 10),
    "o4-mini": (1.1, 4.4),
    "google/gemma-3-27b-it:free": (0.01, 0.01),
    "deepseek/deepseek-r1-0528:free": (0.01, 0.01),
    "gemini-2.5-pro": (2, 12),
    "gemini-2.5-flash": (0.5, 1.0),
    "gemini-3-pro-preview": (2, 12),
    "gemini-3-flash-preview": (0.5, 1.0),
}


class LLMAgentConfig(BaseModel):
    """Configuration for instantiating an LLM Agent.

    Attributes:
        model: The model identifier string (e.g., "gpt-4o").
        kwargs: Default keyword arguments passed to the API
            (e.g., temperature, top_p, max_tokens).
    """

    model: str
    kwargs: Dict[str, Any] = Field(default_factory=dict)


class LLMTasksConfig(BaseModel):
    """Retry and resilience policies for LLM task execution.

    Attributes:
        call_max_retries: Max attempts for raw API calls.
        call_retry_delay: Seconds between API call retries.
        validator_max_retries: Max attempts for output validation.
        validator_retry_delay: Seconds between validation retries.
    """

    call_max_retries: int = 10
    call_retry_delay: int = 2
    validator_max_retries: int = 5
    validator_retry_delay: int = 2


class CallOptions(BaseModel):
    """Per-call parameter overrides.

    Merge priority (highest wins):
        CallOptions.extra > CallOptions explicit fields > LLMAgentConfig.kwargs
    """

    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    response_format: Optional[dict] = None
    extra: Dict[str, Any] = Field(default_factory=dict)

    def merge_with(self, base_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Merge onto base kwargs with clear priority.

        Returns a new dict ready for the API call.
        """
        merged = dict(base_kwargs)

        # Layer 2: explicit fields override base
        for field_name in ("temperature", "max_tokens", "top_p", "response_format"):
            value = getattr(self, field_name)
            if value is not None:
                merged[field_name] = value

        # Layer 3: extra overrides everything
        merged.update(self.extra)

        return merged
