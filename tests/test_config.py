"""Tests for config module."""

from llm_agent_kit.config import CallOptions, LLMAgentConfig, LLMTasksConfig, MODEL_COSTS


def test_llm_agent_config_defaults():
    cfg = LLMAgentConfig(model="gpt-4o")
    assert cfg.model == "gpt-4o"
    assert cfg.kwargs == {}


def test_llm_agent_config_with_kwargs():
    cfg = LLMAgentConfig(model="gpt-4o", kwargs={"temperature": 0.5})
    assert cfg.kwargs["temperature"] == 0.5


def test_llm_tasks_config_defaults():
    cfg = LLMTasksConfig()
    assert cfg.call_max_retries == 10
    assert cfg.call_retry_delay == 2
    assert cfg.validator_max_retries == 5
    assert cfg.validator_retry_delay == 2


def test_model_costs_registry():
    assert "gpt-4o" in MODEL_COSTS
    assert len(MODEL_COSTS["gpt-4o"]) == 2


def test_call_options_merge_empty():
    opts = CallOptions()
    result = opts.merge_with({"temperature": 0.7})
    assert result == {"temperature": 0.7}


def test_call_options_merge_explicit_overrides():
    opts = CallOptions(temperature=0.2, max_tokens=100)
    result = opts.merge_with({"temperature": 0.7, "top_p": 0.9})
    assert result["temperature"] == 0.2
    assert result["max_tokens"] == 100
    assert result["top_p"] == 0.9


def test_call_options_merge_extra_highest_priority():
    opts = CallOptions(temperature=0.2, extra={"temperature": 0.0, "custom": True})
    result = opts.merge_with({"temperature": 0.7})
    # extra overrides explicit field
    assert result["temperature"] == 0.0
    assert result["custom"] is True
