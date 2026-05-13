"""
LLM Agent
=========

Core agent class providing both low-level (``call`` / ``stream``)
and high-level (``run``) APIs, backed by pluggable providers and recorders.
"""

import base64
import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any, Dict, List, Optional, TypeVar, Union, overload

from llm_agent_kit._types import Paths
from llm_agent_kit._utils import get_mime_type, setup_path
from llm_agent_kit.config import CallOptions, LLMAgentConfig, LLMTasksConfig
from llm_agent_kit.errors import (
    APICallError,
    MaxRetriesExceededError,
    MaxValidationRetriesExceededError,
    OutputValidationError,
)
from llm_agent_kit.provider import create_provider
from llm_agent_kit.provider.base import BaseProvider
from llm_agent_kit.recorder import BaseRecorder, DefaultRecorder
from llm_agent_kit.schemas import LLMTaskOutputs, Message
from llm_agent_kit.task import LLMTask, T

logger = logging.getLogger("llm_agent_kit.task")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _image_to_base64(path: Paths) -> str:
    """Read an image file and encode it as a Base64 string."""
    p = setup_path(path, is_file=True, mkdir=False)
    with p.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _build_messages(
    prompt: str,
    image_path_list: Optional[List[Paths]] = None,
) -> List[Message]:
    """Construct the canonical Message list for a chat completion."""
    if image_path_list:
        content_list: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img_path in image_path_list:
            mime = get_mime_type(img_path)
            if not mime.startswith("image/"):
                raise ValueError(f"Invalid image file or unknown MIME type: {img_path}")
            b64 = _image_to_base64(img_path)
            content_list.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })
        return [{"role": "user", "content": content_list}]
    else:
        return [{"role": "user", "content": prompt}]


def _merge_kwargs(
    base_kwargs: Dict[str, Any],
    call_options: Optional[CallOptions],
) -> Dict[str, Any]:
    """Merge CallOptions on top of base kwargs."""
    if call_options is None:
        return dict(base_kwargs)
    return call_options.merge_with(base_kwargs)


# ---------------------------------------------------------------------------
# Retryable API errors from the OpenAI SDK
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    """Check if an exception is a transient API error worth retrying."""
    try:
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )
        return isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError))
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# LLMAgent
# ---------------------------------------------------------------------------

class LLMAgent:
    """Core agent for interacting with LLM providers.

    Provides:
    - ``call()`` / ``acall()``: low-level raw calls with retry.
    - ``stream()`` / ``astream()``: low-level streaming.
    - ``run()`` / ``arun()``: high-level structured task execution
      with template loading, output validation, and retry.
    """

    def __init__(
        self,
        llm_model_config: LLMAgentConfig,
        task_config: Optional[LLMTasksConfig] = None,
        log_dir: Optional[Paths] = None,
        provider: Optional[BaseProvider] = None,
        recorder: Optional[BaseRecorder] = None,
    ):
        self.model = llm_model_config.model
        self.log_dir = log_dir
        self._kwargs = llm_model_config.kwargs
        self._task_config = task_config or LLMTasksConfig()
        self._provider = provider or create_provider()
        self._recorder = recorder or DefaultRecorder(self.model, log_dir)

    # ===================================================================
    # Low-level API
    # ===================================================================

    def call(
        self,
        prompt: str,
        image_path_list: Optional[List[Paths]] = None,
        n: int = 1,
        options: Optional[CallOptions] = None,
    ) -> Union[str, List[str]]:
        """Raw LLM call with retry logic.

        Returns a single string when ``n=1``, otherwise a list of strings.
        """
        messages = _build_messages(prompt, image_path_list)
        merged = _merge_kwargs(self._kwargs, options)
        max_retries = self._task_config.call_max_retries

        self._recorder.on_call_start(self.model, messages)

        for attempt in range(1, max_retries + 1):
            try:
                start = time.perf_counter_ns()
                response = self._provider.chat(
                    messages=messages, model=self.model, n=n, **merged
                )
                latency = (time.perf_counter_ns() - start) / 1e9

                raw_contents = response.content
                output = raw_contents[0] if n == 1 else raw_contents

                self._recorder.on_call_end(
                    model=self.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_seconds=latency,
                    response=str(output),
                )
                return output

            except Exception as e:
                self._recorder.on_call_error(self.model, e, attempt)
                if _is_retryable(e) and attempt < max_retries:
                    logger.warning("LLM call failed (attempt %d/%d): %s", attempt, max_retries, e)
                    time.sleep(self._task_config.call_retry_delay)
                elif _is_retryable(e):
                    raise MaxRetriesExceededError(
                        f"LLM call failed after {max_retries} attempts"
                    ) from e
                else:
                    raise APICallError(str(e)) from e

        # Should not be reached, but satisfy type checker
        raise MaxRetriesExceededError("LLM call failed")  # pragma: no cover

    def stream(
        self,
        prompt: str,
        image_path_list: Optional[List[Paths]] = None,
        options: Optional[CallOptions] = None,
    ) -> Iterator[str]:
        """Streaming raw LLM call. Yields text chunks."""
        messages = _build_messages(prompt, image_path_list)
        merged = _merge_kwargs(self._kwargs, options)
        return self._provider.stream(messages=messages, model=self.model, **merged)

    # ===================================================================
    # High-level structured API
    # ===================================================================

    @overload
    def run(self, task: LLMTask[T]) -> T: ...

    @overload
    def run(self, task: LLMTask[T], n: int) -> List[T]: ...

    def run(self, task, n=1):
        """Execute a structured LLM task with validation and retry.

        When ``n=1`` returns a single validated output.
        When ``n>1`` returns a list of validated outputs.
        """
        prompt = task.build_prompt()
        max_retries = self._task_config.validator_max_retries
        options = task.call_options

        for attempt in range(1, max_retries + 1):
            try:
                raw = self.call(
                    prompt,
                    image_path_list=task.image_path_list,
                    n=n,
                    options=options,
                )

                if n == 1:
                    return task.validate(raw)
                else:
                    return [task.validate(r) for r in raw]

            except OutputValidationError:
                if attempt < max_retries:
                    logger.warning(
                        "Validation failed (attempt %d/%d), retrying...",
                        attempt, max_retries,
                    )
                    time.sleep(self._task_config.validator_retry_delay)
                else:
                    raise MaxValidationRetriesExceededError(
                        f"Output validation failed after {max_retries} attempts"
                    )

        raise MaxValidationRetriesExceededError("Validation failed")  # pragma: no cover

    # ===================================================================
    # Async low-level API
    # ===================================================================

    async def acall(
        self,
        prompt: str,
        image_path_list: Optional[List[Paths]] = None,
        n: int = 1,
        options: Optional[CallOptions] = None,
    ) -> Union[str, List[str]]:
        """Async raw LLM call with retry logic."""
        import asyncio

        messages = _build_messages(prompt, image_path_list)
        merged = _merge_kwargs(self._kwargs, options)
        max_retries = self._task_config.call_max_retries

        self._recorder.on_call_start(self.model, messages)

        for attempt in range(1, max_retries + 1):
            try:
                start = time.perf_counter_ns()
                response = await self._provider.achat(
                    messages=messages, model=self.model, n=n, **merged
                )
                latency = (time.perf_counter_ns() - start) / 1e9

                raw_contents = response.content
                output = raw_contents[0] if n == 1 else raw_contents

                self._recorder.on_call_end(
                    model=self.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    latency_seconds=latency,
                    response=str(output),
                )
                return output

            except Exception as e:
                self._recorder.on_call_error(self.model, e, attempt)
                if _is_retryable(e) and attempt < max_retries:
                    logger.warning("Async LLM call failed (attempt %d/%d): %s", attempt, max_retries, e)
                    await asyncio.sleep(self._task_config.call_retry_delay)
                elif _is_retryable(e):
                    raise MaxRetriesExceededError(
                        f"Async LLM call failed after {max_retries} attempts"
                    ) from e
                else:
                    raise APICallError(str(e)) from e

        raise MaxRetriesExceededError("Async LLM call failed")  # pragma: no cover

    async def astream(
        self,
        prompt: str,
        image_path_list: Optional[List[Paths]] = None,
        options: Optional[CallOptions] = None,
    ) -> AsyncIterator[str]:
        """Async streaming raw LLM call. Yields text chunks."""
        messages = _build_messages(prompt, image_path_list)
        merged = _merge_kwargs(self._kwargs, options)
        async for chunk in self._provider.astream(
            messages=messages, model=self.model, **merged
        ):
            yield chunk

    # ===================================================================
    # Async high-level structured API
    # ===================================================================

    @overload
    async def arun(self, task: LLMTask[T]) -> T: ...

    @overload
    async def arun(self, task: LLMTask[T], n: int) -> List[T]: ...

    async def arun(self, task, n=1):
        """Async execute a structured LLM task with validation and retry."""
        import asyncio

        prompt = task.build_prompt()
        max_retries = self._task_config.validator_max_retries
        options = task.call_options

        for attempt in range(1, max_retries + 1):
            try:
                raw = await self.acall(
                    prompt,
                    image_path_list=task.image_path_list,
                    n=n,
                    options=options,
                )

                if n == 1:
                    return task.validate(raw)
                else:
                    return [task.validate(r) for r in raw]

            except OutputValidationError:
                if attempt < max_retries:
                    logger.warning(
                        "Async validation failed (attempt %d/%d), retrying...",
                        attempt, max_retries,
                    )
                    await asyncio.sleep(self._task_config.validator_retry_delay)
                else:
                    raise MaxValidationRetriesExceededError(
                        f"Async output validation failed after {max_retries} attempts"
                    )

        raise MaxValidationRetriesExceededError("Async validation failed")  # pragma: no cover

    # ===================================================================
    # Utility
    # ===================================================================

    def write_record(self, save_path: Paths) -> None:
        """Dump usage stats to file (only works with DefaultRecorder)."""
        if hasattr(self._recorder, "write_record"):
            self._recorder.write_record(save_path)
