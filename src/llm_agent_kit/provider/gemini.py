"""
Gemini Provider
===============

Google Gemini provider via the ``google-genai`` SDK.
Requires: ``pip install llm-agent-kit[gemini]``
"""

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any, List, Optional

from dotenv import load_dotenv

from llm_agent_kit.errors import ClientError
from llm_agent_kit.provider.base import BaseProvider, ChatResponse
from llm_agent_kit.schemas import Message


def _messages_to_gemini_contents(messages: List[Message]) -> tuple:
    """Convert canonical Message list to Gemini (system_instruction, contents).

    Returns:
        (system_instruction_text | None, contents_list)
    """
    system_text: Optional[str] = None
    contents: list = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            # Gemini uses system_instruction parameter, not a system message
            system_text = content if isinstance(content, str) else str(content)
            continue

        # Map roles: "assistant" -> "model" for Gemini
        gemini_role = "model" if role == "assistant" else "user"

        if isinstance(content, str):
            contents.append({"role": gemini_role, "parts": [{"text": content}]})
        elif isinstance(content, list):
            # Multimodal: convert OpenAI content parts to Gemini parts
            parts: list = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"text": part["text"]})
                elif part.get("type") == "image_url":
                    # Pass the data URL as inline_data
                    url = part["image_url"]["url"]
                    if url.startswith("data:"):
                        # data:image/jpeg;base64,<data>
                        header, b64_data = url.split(",", 1)
                        mime = header.split(":")[1].split(";")[0]
                        parts.append({
                            "inline_data": {"mime_type": mime, "data": b64_data}
                        })
                    else:
                        parts.append({"text": f"[Image: {url}]"})
                else:
                    parts.append({"text": str(part)})
            contents.append({"role": gemini_role, "parts": parts})

    return system_text, contents


class GeminiProvider(BaseProvider):
    """Google Gemini provider via google-genai SDK."""

    def __init__(self, api_key: Optional[str] = None):
        load_dotenv()

        try:
            from google import genai
        except ImportError:
            raise ImportError(
                "google-genai is required for GeminiProvider. "
                "Install it with: pip install llm-agent-kit[gemini]"
            )

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ClientError(
                "API key not provided and environment variable 'GEMINI_API_KEY' is not set."
            )

        try:
            self._client = genai.Client(api_key=resolved_key)
        except Exception as e:
            raise ClientError(f"Failed to create Gemini client: {e}") from e

        self._genai = genai

    @staticmethod
    def _extract_candidate_text(candidate) -> str:
        """Extract text from a Candidate, handling thinking-model multi-part responses."""
        # Try .text property first (works on some SDK versions)
        try:
            return candidate.text or ""
        except (AttributeError, ValueError):
            pass
        # Fallback: iterate content.parts, take last text part (skip thinking)
        if hasattr(candidate, "content") and hasattr(candidate.content, "parts"):
            for part in reversed(candidate.content.parts):
                if hasattr(part, "text") and part.text:
                    return part.text
        return ""

    # ---- Chat ----

    def chat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        system_text, contents = _messages_to_gemini_contents(messages)

        config_kwargs: dict = dict(kwargs)
        if system_text:
            config_kwargs["system_instruction"] = system_text
        if n > 1:
            config_kwargs["candidate_count"] = n

        config = self._genai.types.GenerateContentConfig(**config_kwargs)

        response = self._client.models.generate_content(
            model=model, contents=contents, config=config
        )

        texts = [self._extract_candidate_text(c) for c in response.candidates] if response.candidates else [""]
        usage = response.usage_metadata
        return ChatResponse(
            content=texts,
            input_tokens=usage.prompt_token_count if usage else 0,
            output_tokens=usage.candidates_token_count if usage else 0,
        )

    async def achat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        system_text, contents = _messages_to_gemini_contents(messages)

        config_kwargs: dict = dict(kwargs)
        if system_text:
            config_kwargs["system_instruction"] = system_text
        if n > 1:
            config_kwargs["candidate_count"] = n

        config = self._genai.types.GenerateContentConfig(**config_kwargs)

        response = await self._client.aio.models.generate_content(
            model=model, contents=contents, config=config
        )

        texts = [self._extract_candidate_text(c) for c in response.candidates] if response.candidates else [""]
        usage = response.usage_metadata
        return ChatResponse(
            content=texts,
            input_tokens=usage.prompt_token_count if usage else 0,
            output_tokens=usage.candidates_token_count if usage else 0,
        )

    # ---- Streaming ----

    def stream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> Iterator[str]:
        system_text, contents = _messages_to_gemini_contents(messages)

        config_kwargs: dict = dict(kwargs)
        if system_text:
            config_kwargs["system_instruction"] = system_text

        config = self._genai.types.GenerateContentConfig(**config_kwargs)

        for chunk in self._client.models.generate_content_stream(
            model=model, contents=contents, config=config
        ):
            if chunk.text:
                yield chunk.text

    async def astream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        system_text, contents = _messages_to_gemini_contents(messages)

        config_kwargs: dict = dict(kwargs)
        if system_text:
            config_kwargs["system_instruction"] = system_text

        config = self._genai.types.GenerateContentConfig(**config_kwargs)

        async for chunk in self._client.aio.models.generate_content_stream(
            model=model, contents=contents, config=config
        ):
            if chunk.text:
                yield chunk.text
