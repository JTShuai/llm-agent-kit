"""Tests for LLMTask: template loading, JSON extraction, validation."""

import tempfile
from pathlib import Path

import pytest

from llm_agent_kit.errors import OutputValidationError, TemplateError
from llm_agent_kit.schemas import LLMTaskOutputs, PromptArgs
from llm_agent_kit.task import LLMTask, extract_json


# ---- Test schemas ----

class SimpleArgs(PromptArgs):
    name: str

class SimpleOutput(LLMTaskOutputs):
    greeting: str


# ---- extract_json ----

def test_extract_json_fenced():
    raw = 'Here is the result:\n```json\n{"greeting": "hi"}\n```\nDone.'
    assert extract_json(raw) == '{"greeting": "hi"}'


def test_extract_json_bare():
    raw = '{"greeting": "hi"}'
    assert extract_json(raw) == '{"greeting": "hi"}'


def test_extract_json_with_preamble():
    raw = 'Here is the JSON you requested:\n{"greeting": "hi"}\nEnd of response.'
    assert extract_json(raw) == '{"greeting": "hi"}'


def test_extract_json_nested():
    raw = '{"outer": {"inner": 1}}'
    assert extract_json(raw) == '{"outer": {"inner": 1}}'


def test_extract_json_array():
    raw = 'Result: [1, 2, 3] done'
    assert extract_json(raw) == '[1, 2, 3]'


def test_extract_json_fallback():
    raw = "no json here"
    assert extract_json(raw) == "no json here"


# ---- LLMTask.build_prompt ----

def test_build_prompt(tmp_path):
    template = tmp_path / "test.txt"
    template.write_text("Hello {name}!")
    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="World"),
        output_type=SimpleOutput,
    )
    assert task.build_prompt() == "Hello World!"


def test_build_prompt_missing_file():
    task = LLMTask(
        prompt_template_path="/nonexistent/template.txt",
        prompt_args=SimpleArgs(name="X"),
        output_type=SimpleOutput,
    )
    with pytest.raises(TemplateError):
        task.build_prompt()


def test_build_prompt_missing_variable(tmp_path):
    template = tmp_path / "test.txt"
    template.write_text("Hello {name} {missing}!")
    task = LLMTask(
        prompt_template_path=str(template),
        prompt_args=SimpleArgs(name="World"),
        output_type=SimpleOutput,
    )
    with pytest.raises(TemplateError, match="missing"):
        task.build_prompt()


# ---- LLMTask.validate ----

def test_validate_success():
    task = LLMTask(
        prompt_template_path="dummy.txt",
        prompt_args=SimpleArgs(name="X"),
        output_type=SimpleOutput,
    )
    result = task.validate('{"greeting": "hello"}')
    assert result.greeting == "hello"


def test_validate_with_markdown():
    task = LLMTask(
        prompt_template_path="dummy.txt",
        prompt_args=SimpleArgs(name="X"),
        output_type=SimpleOutput,
    )
    result = task.validate('```json\n{"greeting": "hello"}\n```')
    assert result.greeting == "hello"


def test_validate_failure():
    task = LLMTask(
        prompt_template_path="dummy.txt",
        prompt_args=SimpleArgs(name="X"),
        output_type=SimpleOutput,
    )
    with pytest.raises(OutputValidationError):
        task.validate('{"wrong_field": "value"}')
