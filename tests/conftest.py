"""Shared fixtures for llm-agent-kit tests."""

from dataclasses import dataclass
from typing import Any, List
from unittest.mock import MagicMock

import pytest

from llm_agent_kit.provider.base import BaseProvider, ChatResponse
from llm_agent_kit.schemas import Message


class FakeProvider(BaseProvider):
    """In-memory provider for testing. Returns canned responses."""

    def __init__(self, responses: List[str] | None = None, fail_times: int = 0):
        self._responses = responses or ['{"reasoning": "test", "answer": "42"}']
        self._call_count = 0
        self._fail_times = fail_times

    def chat(self, messages: List[Message], model: str, n: int = 1, **kwargs: Any) -> ChatResponse:
        self._call_count += 1
        if self._call_count <= self._fail_times:
            from openai import RateLimitError
            raise RateLimitError(
                message="rate limited",
                response=MagicMock(status_code=429, headers={}),
                body=None,
            )
        idx = min(self._call_count - self._fail_times - 1, len(self._responses) - 1)
        text = self._responses[idx]
        return ChatResponse(
            content=[text] * n,
            input_tokens=10,
            output_tokens=20,
        )

    async def achat(self, messages, model, n=1, **kwargs):
        return self.chat(messages, model, n, **kwargs)

    def stream(self, messages, model, **kwargs):
        yield "hello "
        yield "world"

    async def astream(self, messages, model, **kwargs):
        yield "hello "
        yield "world"


@pytest.fixture
def fake_provider():
    return FakeProvider()


@pytest.fixture
def fake_provider_factory():
    """Factory that creates FakeProvider with custom responses."""
    def _factory(responses=None, fail_times=0):
        return FakeProvider(responses=responses, fail_times=fail_times)
    return _factory
