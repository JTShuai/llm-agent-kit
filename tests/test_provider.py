"""Tests for provider module (factory, env var handling)."""

import os
from unittest.mock import patch

import pytest

from llm_agent_kit.errors import ClientError
from llm_agent_kit.provider import create_provider
from llm_agent_kit.provider.base import BaseProvider, ChatResponse


def test_chat_response_dataclass():
    r = ChatResponse(content=["hello"], input_tokens=10, output_tokens=20)
    assert r.content == ["hello"]
    assert r.input_tokens == 10


def test_chat_response_defaults():
    r = ChatResponse()
    assert r.content == []
    assert r.input_tokens == 0


def test_create_provider_unsupported_type():
    with pytest.raises(ClientError, match="Unsupported"):
        create_provider(client_type="UnknownProvider")


def test_create_provider_openai_missing_key():
    with patch.dict(os.environ, {}, clear=True):
        # Remove all env vars to ensure API_KEY is missing
        env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "OPENAI_API_KEY")}
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ClientError):
                create_provider(client_type="OpenAI")


def test_base_provider_is_abstract():
    """Cannot instantiate BaseProvider directly."""
    with pytest.raises(TypeError):
        BaseProvider()
