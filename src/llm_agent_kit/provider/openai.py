"""
OpenAI Provider
===============

Supports standard OpenAI and any OpenAI-compatible API
(vLLM, Ollama, LiteLLM, etc.) via configurable ``base_url``.
"""

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any, List, Optional

from dotenv import load_dotenv

from llm_agent_kit.errors import ClientError
from llm_agent_kit.provider.base import BaseProvider, ChatResponse
from llm_agent_kit.schemas import Message


class OpenAIProvider(BaseProvider):
    """OpenAI and OpenAI-compatible provider."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        load_dotenv()

        from openai import AsyncOpenAI, OpenAI

        resolved_key = api_key or os.environ.get("API_KEY")
        if not resolved_key:
            raise ClientError(
                "API key not provided and environment variable 'API_KEY' is not set."
            )

        resolved_url = base_url or os.environ.get("BASE_URL")

        self._timeout = timeout

        try:
            client_kwargs: dict[str, Any] = dict(api_key=resolved_key, base_url=resolved_url)
            if timeout is not None:
                client_kwargs["timeout"] = timeout
            self._client = OpenAI(**client_kwargs)
        except Exception as e:
            raise ClientError(f"Failed to create OpenAI client: {e}") from e

        self._AsyncOpenAI = AsyncOpenAI
        self._resolved_key = resolved_key
        self._resolved_url = resolved_url
        self._async_client: Optional[Any] = None

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            client_kwargs: dict[str, Any] = dict(
                api_key=self._resolved_key, base_url=self._resolved_url
            )
            if self._timeout is not None:
                client_kwargs["timeout"] = self._timeout
            self._async_client = self._AsyncOpenAI(**client_kwargs)
        return self._async_client

    # ---- Chat ----

    def chat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        response = self._client.chat.completions.create(
            model=model, messages=messages, n=n, **kwargs  # type: ignore[arg-type]
        )
        return ChatResponse(
            content=[c.message.content or "" for c in response.choices],
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )

    async def achat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        client = self._get_async_client()
        response = await client.chat.completions.create(
            model=model, messages=messages, n=n, **kwargs  # type: ignore[arg-type]
        )
        return ChatResponse(
            content=[c.message.content or "" for c in response.choices],
            input_tokens=response.usage.prompt_tokens if response.usage else 0,
            output_tokens=response.usage.completion_tokens if response.usage else 0,
        )

    # ---- Streaming ----

    def stream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> Iterator[str]:
        response = self._client.chat.completions.create(
            model=model, messages=messages, stream=True, **kwargs  # type: ignore[arg-type]
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    async def astream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        client = self._get_async_client()
        response = await client.chat.completions.create(
            model=model, messages=messages, stream=True, **kwargs  # type: ignore[arg-type]
        )
        async for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
