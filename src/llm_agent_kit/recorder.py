"""
Pluggable Recorder
==================

Abstract interface and default implementation for recording
LLM call metrics (tokens, costs, latency).
"""

import json
import logging
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from llm_agent_kit._types import Paths
from llm_agent_kit._utils import setup_path
from llm_agent_kit.config import MODEL_COSTS

usage_logger = logging.getLogger("llm_agent_kit.usage")
execution_logger = logging.getLogger("llm_agent_kit.execution")


class BaseRecorder(ABC):
    """Interface for recording LLM call metrics.

    Implement this to integrate with Prometheus, OpenTelemetry,
    or any custom monitoring system.
    """

    @abstractmethod
    def on_call_start(self, model: str, messages: list) -> None:
        """Called before an LLM API request."""

    @abstractmethod
    def on_call_end(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_seconds: float,
        response: str,
    ) -> None:
        """Called after a successful LLM API response."""

    @abstractmethod
    def on_call_error(self, model: str, error: Exception, attempt: int) -> None:
        """Called when an LLM API call fails."""


class NullRecorder(BaseRecorder):
    """No-op recorder for when tracking is not needed."""

    def on_call_start(self, model: str, messages: list) -> None:
        pass

    def on_call_end(self, model: str, input_tokens: int, output_tokens: int,
                    latency_seconds: float, response: str) -> None:
        pass

    def on_call_error(self, model: str, error: Exception, attempt: int) -> None:
        pass


class DefaultRecorder(BaseRecorder):
    """Default implementation: token/cost tracking with logging.

    Preserves the original UniDomain _LLMRecorder behaviour:
    cost calculation via MODEL_COSTS, JSON file export, and
    structured logging.
    """

    def __init__(self, model_name: str, log_dir: Optional[Paths] = None):
        self.model_name = model_name
        self.log_dir = str(log_dir) if log_dir else None
        self._last_messages: list = []
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thinking_time_seconds = 0.0
        self.total_costs = 0.0

        if model_name not in MODEL_COSTS:
            usage_logger.warning(
                "Cost of %s is not set, failed to record costs.", model_name
            )

    def on_call_start(self, model: str, messages: list) -> None:
        self._last_messages = messages

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        prices = MODEL_COSTS.get(self.model_name, (0.0, 0.0))
        return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000

    def on_call_end(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_seconds: float,
        response: str,
    ) -> None:
        cost = self._calculate_cost(input_tokens, output_tokens)

        self.total_calls += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_thinking_time_seconds += latency_seconds
        self.total_costs += cost

        call_id = str(uuid.uuid4())
        usage_logger.info(
            "",
            extra={
                "call_id": call_id,
                "model_name": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_seconds": latency_seconds,
                "cost": cost,
                "total_costs_to_now": self.total_costs,
                "log_dir": self.log_dir,
            },
        )
        execution_logger.info(
            "",
            extra={
                "log_type": "llm_agent",
                "call_id": call_id,
                "prompt": str(self._last_messages),
                "response": str(response),
                "log_dir": self.log_dir,
            },
        )

    def on_call_error(self, model: str, error: Exception, attempt: int) -> None:
        usage_logger.error(
            "LLM call failed: %s (attempt %d)", error, attempt,
            extra={"model_name": model, "log_dir": self.log_dir},
        )

    def clear_record(self) -> None:
        """Reset accumulative usage."""
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thinking_time_seconds = 0.0
        self.total_costs = 0.0

    def write_record(self, save_path: Paths) -> None:
        """Save accumulative usage to a JSON file and reset counters."""
        save_path = setup_path(save_path, is_file=True)

        usage: dict = {}
        p = Path(save_path)
        if p.exists():
            try:
                with p.open("r", encoding="utf-8") as f:
                    usage = json.load(f)
            except json.JSONDecodeError:
                pass

        usage["nums_llm_call"] = self.total_calls
        usage["input_tokens"] = self.total_input_tokens
        usage["output_tokens"] = self.total_output_tokens
        usage["thinking_time"] = self.total_thinking_time_seconds
        usage["costs"] = self.total_costs

        with p.open("w", encoding="utf-8") as f:
            json.dump(usage, f, ensure_ascii=False, indent=4)

        self.clear_record()
