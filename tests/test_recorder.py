"""Tests for the recorder module."""

import json

from llm_agent_kit.config import MODEL_COSTS
from llm_agent_kit.recorder import BaseRecorder, DefaultRecorder, NullRecorder


def test_null_recorder_no_op():
    """NullRecorder methods should not raise."""
    r = NullRecorder()
    r.on_call_start("gpt-4o", [])
    r.on_call_end("gpt-4o", 100, 200, 1.5, "response")
    r.on_call_error("gpt-4o", RuntimeError("test"), 1)


def test_default_recorder_tracks_costs():
    r = DefaultRecorder("gpt-4o")
    r.on_call_end("gpt-4o", 1_000_000, 1_000_000, 1.0, "resp")

    input_price, output_price = MODEL_COSTS["gpt-4o"]
    expected = input_price + output_price  # per 1M tokens
    assert abs(r.total_costs - expected) < 0.001
    assert r.total_calls == 1
    assert r.total_input_tokens == 1_000_000
    assert r.total_output_tokens == 1_000_000


def test_default_recorder_write_record(tmp_path):
    r = DefaultRecorder("gpt-4o")
    r.on_call_end("gpt-4o", 100, 200, 0.5, "resp")

    save_path = tmp_path / "usage.json"
    r.write_record(str(save_path))

    data = json.loads(save_path.read_text())
    assert data["nums_llm_call"] == 1
    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 200
    assert "costs" in data

    # Counters should be reset
    assert r.total_calls == 0


def test_default_recorder_clear():
    r = DefaultRecorder("gpt-4o")
    r.on_call_end("gpt-4o", 100, 200, 0.5, "resp")
    r.clear_record()
    assert r.total_calls == 0
    assert r.total_costs == 0.0


def test_custom_recorder():
    """User can implement BaseRecorder."""
    calls = []

    class MyRecorder(BaseRecorder):
        def on_call_start(self, model, messages):
            calls.append(("start", model))

        def on_call_end(self, model, input_tokens, output_tokens, latency_seconds, response):
            calls.append(("end", model, input_tokens))

        def on_call_error(self, model, error, attempt):
            calls.append(("error", model, attempt))

    r = MyRecorder()
    r.on_call_start("test", [])
    r.on_call_end("test", 10, 20, 0.1, "ok")
    r.on_call_error("test", RuntimeError("fail"), 1)

    assert len(calls) == 3
    assert calls[0] == ("start", "test")
    assert calls[1] == ("end", "test", 10)
    assert calls[2] == ("error", "test", 1)
