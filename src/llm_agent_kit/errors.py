"""
Unified Exception Hierarchy
============================

All exceptions raised by llm-agent-kit inherit from ``LLMError``.
Users can catch ``LLMError`` for broad handling or specific subclasses
for fine-grained control.
"""


class LLMError(Exception):
    """Base exception for all llm-agent-kit errors."""


class ClientError(LLMError):
    """Client / provider setup or authentication errors."""


class APICallError(LLMError):
    """Wraps transient network errors (rate-limit, timeout, connection, server)."""


class MaxRetriesExceededError(APICallError):
    """All retry attempts exhausted for an API call."""


class OutputValidationError(LLMError):
    """LLM output failed JSON parsing or Pydantic validation."""


class MaxValidationRetriesExceededError(OutputValidationError):
    """All retry attempts exhausted for output validation."""


class TemplateError(LLMError):
    """Prompt template loading or formatting errors."""
