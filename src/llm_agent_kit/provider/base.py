"""
Base Provider
=============

Abstract interface that all LLM providers must implement.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any, Dict, List

from llm_agent_kit.schemas import Message


@dataclass
class ChatResponse:
    """Unified response from any provider.

    Attributes:
        content: One string per ``n`` choices.
        input_tokens: Number of prompt tokens consumed.
        output_tokens: Number of completion tokens generated.
    """

    content: List[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class BaseProvider(ABC):
    """Interface that all LLM providers must implement."""

    # ---- Chat (batch) ----

    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        """Synchronous chat completion."""

    @abstractmethod
    async def achat(
        self,
        messages: List[Message],
        model: str,
        n: int = 1,
        **kwargs: Any,
    ) -> ChatResponse:
        """Asynchronous chat completion."""

    # ---- Streaming ----

    @abstractmethod
    def stream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Synchronous streaming chat completion. Yields text chunks."""

    @abstractmethod
    async def astream(
        self,
        messages: List[Message],
        model: str,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Asynchronous streaming chat completion. Yields text chunks."""
