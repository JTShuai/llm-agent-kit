"""Tests for the error hierarchy."""

from llm_agent_kit.errors import (
    APICallError,
    ClientError,
    LLMError,
    MaxRetriesExceededError,
    MaxValidationRetriesExceededError,
    OutputValidationError,
    TemplateError,
)


def test_hierarchy():
    """All errors inherit from LLMError."""
    assert issubclass(ClientError, LLMError)
    assert issubclass(APICallError, LLMError)
    assert issubclass(MaxRetriesExceededError, APICallError)
    assert issubclass(OutputValidationError, LLMError)
    assert issubclass(MaxValidationRetriesExceededError, OutputValidationError)
    assert issubclass(TemplateError, LLMError)


def test_catch_broad():
    """Can catch all errors with LLMError."""
    try:
        raise MaxRetriesExceededError("boom")
    except LLMError as e:
        assert "boom" in str(e)


def test_catch_specific():
    """Can catch specific error types."""
    try:
        raise OutputValidationError("bad json")
    except OutputValidationError as e:
        assert "bad json" in str(e)
