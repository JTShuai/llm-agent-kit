"""Tests for LLMAgent: call, run, retry logic, streaming."""

import pytest

from llm_agent_kit.agent import LLMAgent
from llm_agent_kit.config import CallOptions, LLMAgentConfig, LLMTasksConfig
from llm_agent_kit.errors import MaxRetriesExceededError, MaxValidationRetriesExceededError
from llm_agent_kit.recorder import NullRecorder
from llm_agent_kit.schemas import LLMTaskOutputs, PromptArgs
from llm_agent_kit.task import LLMTask


# ---- Test schemas ----

class SimpleArgs(PromptArgs):
    name: str

class SimpleOutput(LLMTaskOutputs):
    reasoning: str
    answer: str


# ---- Helpers ----

def _make_agent(provider, retries=2, val_retries=2):
    return LLMAgent(
        llm_model_config=LLMAgentConfig(model="test-model"),
        task_config=LLMTasksConfig(
            call_max_retries=retries,
            call_retry_delay=0,
            validator_max_retries=val_retries,
            validator_retry_delay=0,
        ),
        provider=provider,
        recorder=NullRecorder(),
    )


# ---- call() ----

def test_call_returns_string(fake_provider_factory):
    provider = fake_provider_factory(responses=["hello world"])
    agent = _make_agent(provider)
    result = agent.call("Hi")
    assert result == "hello world"


def test_call_n_returns_list(fake_provider_factory):
    provider = fake_provider_factory(responses=["hello"])
    agent = _make_agent(provider)
    result = agent.call("Hi", n=3)
    assert isinstance(result, list)
    assert len(result) == 3


def test_call_with_options(fake_provider_factory):
    provider = fake_provider_factory(responses=["ok"])
    agent = _make_agent(provider)
    result = agent.call("Hi", options=CallOptions(temperature=0.1))
    assert result == "ok"


def test_call_retry_on_rate_limit(fake_provider_factory):
    """Provider fails once with RateLimitError, then succeeds."""
    provider = fake_provider_factory(responses=["recovered"], fail_times=1)
    agent = _make_agent(provider, retries=3)
    result = agent.call("Hi")
    assert result == "recovered"


def test_call_max_retries_exceeded(fake_provider_factory):
    """Provider always fails."""
    provider = fake_provider_factory(responses=["never"], fail_times=100)
    agent = _make_agent(provider, retries=2)
    with pytest.raises(MaxRetriesExceededError):
        agent.call("Hi")


# ---- stream() ----

def test_stream(fake_provider):
    agent = _make_agent(fake_provider)
    chunks = list(agent.stream("Hi"))
    assert chunks == ["hello ", "world"]


# ---- run() ----

def test_run_single(fake_provider_factory, tmp_path):
    template = tmp_path / "t.txt"
    template.write_text("Greet {name}")

    provider = fake_provider_factory(responses=['{"reasoning": "because", "answer": "42"}'])
    agent = _make_agent(provider)

    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="Alice"),
        output_type=SimpleOutput,
    )
    result = agent.run(task)
    assert isinstance(result, SimpleOutput)
    assert result.answer == "42"


def test_run_n(fake_provider_factory, tmp_path):
    template = tmp_path / "t.txt"
    template.write_text("Greet {name}")

    provider = fake_provider_factory(responses=['{"reasoning": "r", "answer": "1"}'])
    agent = _make_agent(provider)

    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="Bob"),
        output_type=SimpleOutput,
    )
    results = agent.run(task, n=2)
    assert isinstance(results, list)
    assert len(results) == 2


def test_run_validation_retry(fake_provider_factory, tmp_path):
    """First response is invalid JSON, second is valid."""
    template = tmp_path / "t.txt"
    template.write_text("Greet {name}")

    provider = fake_provider_factory(
        responses=["not json", '{"reasoning": "ok", "answer": "yes"}']
    )
    agent = _make_agent(provider, val_retries=3)

    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="Eve"),
        output_type=SimpleOutput,
    )
    result = agent.run(task)
    assert result.answer == "yes"


def test_run_validation_exhausted(fake_provider_factory, tmp_path):
    """All responses are invalid."""
    template = tmp_path / "t.txt"
    template.write_text("Greet {name}")

    provider = fake_provider_factory(responses=["not json"])
    agent = _make_agent(provider, val_retries=2)

    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="Mal"),
        output_type=SimpleOutput,
    )
    with pytest.raises(MaxValidationRetriesExceededError):
        agent.run(task)


# ---- async ----

@pytest.mark.asyncio
async def test_acall(fake_provider_factory):
    provider = fake_provider_factory(responses=["async hello"])
    agent = _make_agent(provider)
    result = await agent.acall("Hi")
    assert result == "async hello"


@pytest.mark.asyncio
async def test_arun(fake_provider_factory, tmp_path):
    template = tmp_path / "t.txt"
    template.write_text("Greet {name}")

    provider = fake_provider_factory(responses=['{"reasoning": "r", "answer": "async42"}'])
    agent = _make_agent(provider)

    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="Async"),
        output_type=SimpleOutput,
    )
    result = await agent.arun(task)
    assert result.answer == "async42"
