"""
Azure OpenAI Provider
=====================
"""

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any, List, Optional

from dotenv import load_dotenv

from llm_agent_kit.errors import ClientError
from llm_agent_kit.provider.base import BaseProvider, ChatResponse
from llm_agent_kit.schemas import Message


class AzureProvider(BaseProvider):
    """Azure OpenAI provider."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        api_version: Optional[str] = None,
    ):
        load_dotenv()

        from openai import AsyncAzureOpenAI, AzureOpenAI

        resolved_key = api_key or os.environ.get("API_KEY")
        if not resolved_key:
            raise ClientError(
                "API key not provided and environment variable 'API_KEY' is not set."
            )

        resolved_endpoint = azure_endpoint or os.environ.get("BASE_URL")
        resolved_version = api_version or os.environ.get("API_VERSION")
        if not resolved_version:
            raise ClientError(
                "API version not provided and environment variable 'API_VERSION' is not set."
            )

        try:
            self._client = AzureOpenAI(
                api_key=resolved_key,
                azure_endpoint=resolved_endpoint,
                api_version=resolved_version,
            )
        except Exception as e:
            raise ClientError(f"Failed to create AzureOpenAI client: {e}") from e

        self._AsyncAzureOpenAI = AsyncAzureOpenAI
        self._resolved_key = resolved_key
        self._resolved_endpoint = resolved_endpoint
        self._resolved_version = resolved_version
        self._async_client: Optional[Any] = None

    def _get_async_client(self) -> Any:
        if self._async_client is None:
            self._async_client = self._AsyncAzureOpenAI(
                api_key=self._resolved_key,
                azure_endpoint=self._resolved_endpoint,
                api_version=self._resolved_version,
            )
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
