"""
llm-agent-kit
=============

A modular, plug-and-play LLM agent toolkit with provider abstraction,
structured task execution, and pluggable recording.
"""

import logging

from llm_agent_kit.agent import LLMAgent
from llm_agent_kit.config import CallOptions, LLMAgentConfig, LLMTasksConfig, MODEL_COSTS
from llm_agent_kit.errors import (
    APICallError,
    ClientError,
    LLMError,
    MaxRetriesExceededError,
    MaxValidationRetriesExceededError,
    OutputValidationError,
    TemplateError,
)
from llm_agent_kit.provider import (
    AzureProvider,
    BaseProvider,
    ChatResponse,
    OpenAIProvider,
    create_provider,
)
from llm_agent_kit.recorder import BaseRecorder, DefaultRecorder, NullRecorder
from llm_agent_kit.schemas import LLMTaskOutputs, Message, PromptArgs
from llm_agent_kit.task import LLMTask

# Optional: Gemini
try:
    from llm_agent_kit.provider import GeminiProvider
except ImportError:
    pass

# Optional: Embedding
try:
    from llm_agent_kit.embedding import TextEmbeddingAPI
except ImportError:
    pass

# Library logging best practice
logging.getLogger("llm_agent_kit").addHandler(logging.NullHandler())

__all__ = [
    # Agent
    "LLMAgent",
    # Config
    "LLMAgentConfig",
    "LLMTasksConfig",
    "CallOptions",
    "MODEL_COSTS",
    # Schemas
    "LLMTaskOutputs",
    "PromptArgs",
    "Message",
    # Task
    "LLMTask",
    # Provider
    "BaseProvider",
    "ChatResponse",
    "OpenAIProvider",
    "AzureProvider",
    "GeminiProvider",
    "create_provider",
    # Recorder
    "BaseRecorder",
    "DefaultRecorder",
    "NullRecorder",
    # Errors
    "LLMError",
    "ClientError",
    "APICallError",
    "MaxRetriesExceededError",
    "OutputValidationError",
    "MaxValidationRetriesExceededError",
    "TemplateError",
    # Embedding
    "TextEmbeddingAPI",
]
