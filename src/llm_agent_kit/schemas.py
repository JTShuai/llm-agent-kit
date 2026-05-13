"""
Base Schemas
============

Provides the base classes for structured LLM inputs/outputs and
the canonical message format used throughout the library.
"""

from typing import Literal, Union

from pydantic import BaseModel
from typing_extensions import TypedDict


class LLMTaskOutputs(BaseModel):
    """Base class for all structured LLM outputs.

    Users subclass this in their own project to define task-specific
    output schemas with Pydantic validation.
    """

    pass


class PromptArgs(BaseModel):
    """Base class for all prompt argument schemas.

    Field names must match ``{placeholder}`` names in the
    corresponding prompt template file.
    """

    pass


class Message(TypedDict, total=False):
    """OpenAI-style message — the canonical format for this library.

    All providers convert from this format to their native representation.

    Required:
        role: One of "system", "user", "assistant", "tool".
        content: A string for text, or a list of content parts for multimodal.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: Union[str, list]
