"""
Provider Package
================

Abstraction layer for LLM providers.
"""

import os
from typing import Optional

from llm_agent_kit.errors import ClientError
from llm_agent_kit.provider.base import BaseProvider, ChatResponse

__all__ = [
    "BaseProvider",
    "ChatResponse",
    "OpenAIProvider",
    "AzureProvider",
    "GeminiProvider",
    "create_provider",
]


def _lazy_import_openai():
    from llm_agent_kit.provider.openai import OpenAIProvider
    return OpenAIProvider


def _lazy_import_azure():
    from llm_agent_kit.provider.azure import AzureProvider
    return AzureProvider


def _lazy_import_gemini():
    from llm_agent_kit.provider.gemini import GeminiProvider
    return GeminiProvider


# Eager imports for convenience (OpenAI is a core dependency)
from llm_agent_kit.provider.openai import OpenAIProvider  # noqa: E402
from llm_agent_kit.provider.azure import AzureProvider  # noqa: E402

# Gemini is optional — import may fail
try:
    from llm_agent_kit.provider.gemini import GeminiProvider  # noqa: E402
except ImportError:
    pass  # GeminiProvider won't be available; create_provider handles this


def create_provider(
    client_type: str = "OpenAI",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    api_version: Optional[str] = None,
) -> BaseProvider:
    """Factory that creates the appropriate provider.

    Args:
        client_type: One of ``"OpenAI"``, ``"AzureOpenAI"``, ``"Gemini"``.
            Falls back to the ``CLIENT_TYPE`` environment variable.
        api_key: API key. Falls back to env vars per provider.
        base_url: API base URL (OpenAI/Azure).
        api_version: API version (Azure only).

    Returns:
        A configured :class:`BaseProvider` instance.
    """
    from dotenv import load_dotenv
    load_dotenv()

    resolved_type = client_type or os.environ.get("CLIENT_TYPE", "OpenAI")

    if resolved_type == "OpenAI":
        cls = _lazy_import_openai()
        return cls(api_key=api_key, base_url=base_url)

    elif resolved_type == "AzureOpenAI":
        cls = _lazy_import_azure()
        return cls(api_key=api_key, azure_endpoint=base_url, api_version=api_version)

    elif resolved_type == "Gemini":
        cls = _lazy_import_gemini()
        return cls(api_key=api_key)

    else:
        raise ClientError(f"Unsupported client_type: {resolved_type}")
