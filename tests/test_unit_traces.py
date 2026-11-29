"""Unit tests: trace building, storage, listing, replay inputs and run comparison (in-memory books, tmp dirs)."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from ledger_wizard import traces
from ledger_wizard.agent.loop import AgentRun, ModelCallRecord, ToolCallRecord
from ledger_wizard.agent.prompts import SYSTEM_PROMPT
from ledger_wizard.agent.tools import TOOL_SCHEMAS
from ledger_wizard.config import Settings

pytestmark = pytest.mark.unit

RESPONSE = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [{"type": "tool_use", "id": "t1", "name": "get_accounting_context", "input": {}}],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 1200, "output_tokens": 40, "cache_read_input_tokens": None}}


@pytest.fixture
def scenario(books):
    return SimpleNamespace(name="a_normal", context=books.context, documents=books.documents)


def recorded_run(**kw):
    base = dict(mode="live", model="claude-haiku-5-5", started_at="2026-11-30T10:11:12.345678+00:00",
                duration_ms=1500.0, termination="completed", accepted=True, api_calls=1,
                input_tokens=1200, output_tokens=40,
                model_calls=[ModelCallRecord(iteration=1, latency_ms=900.5, response=RESPONSE)],
                tool_calls=[ToolCallRecord(iteration=1, name="get_accounting_context", input={}, output="ctx",
                                           is_error=False)])
    return AgentRun(**(base | kw))


def test_default_trace_dir_env_and_home(monkeypatch, tmp_path):
    monkeypatch.setenv(traces.TRACE_DIR_ENV, str(tmp_path))
    assert traces.default_trace_dir() == tmp_path
    monkeypatch.delenv(traces.TRACE_DIR_ENV)
    assert traces.default_trace_dir() == Path.home() / ".ledgerwizard" / "traces"


def test_build_trace_contains_configuration_prompt_documents_and_run(scenario, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
    settings = Settings(mode="live")
    trace = traces.build_trace(scenario, settings, recorded_run())
    assert trace["format"] == traces.TRACE_FORMAT and trace["scenario"] == "a_normal"
    assert trace["settings"] == asdict(settings) and trace["settings"]["model"] == "claude-haiku-5-5"
    assert trace["system_prompt"] == SYSTEM_PROMPT and trace["tools"] == TOOL_SCHEMAS
    assert "D001 | supplier_invoice" in trace["task_message"]
    assert set(trace["documents"]) == {"D001", "D002", "D003"} and len(trace["documents"]["D001"]) == 64
    run = trace["run"]
    assert run["model_calls"][0]["response"] == RESPONSE and run["model_calls"][0]["latency_ms"] == 900.5
    assert (run["termination"], run["input_tokens"], run["duration_ms"]) == ("completed", 1200, 1500.0)
    assert run["tool_calls"][0]["output"] == "ctx"
    assert "sk-ant-secret-value" not in json.dumps(trace) and "api_key" not in json.dumps(trace).lower()


def test_save_trace_names_file_and_never_overwrites(scenario, tmp_path):
    trace = traces.build_trace(scenario, Settings(mode="live"), recorded_run())
    path = traces.save_trace(trace, tmp_path / "new" / "dir")
    assert path.name == "2026-11-30T10-11-12_a_normal_live.json"
    assert traces.load_trace(path) == json.loads(json.dumps(trace))
    with pytest.raises(FileExistsError):
        traces.save_trace(trace, tmp_path / "new" / "dir")


def test_load_trace_rejects_unknown_format(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"format": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported trace format 99"):
        traces.load_trace(path)


def test_list_traces_newest_first_and_by_scenario(tmp_path):
    assert traces.list_traces(tmp_path / "missing") == []
    names = ["2026-11-29T09-00-00_a_normal_live.json", "2026-11-30T10-00-00_a_normal_live.json",
             "2026-11-30T11-00-00_fb_cov_hea_m1_0060_live.json", "2026-11-30T12-00-00_a_normal_extra_live.json"]
    for n in names:
        (tmp_path / n).write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    assert [p.name for p in traces.list_traces(tmp_path)] == sorted(names, reverse=True)
    assert [p.name for p in traces.list_traces(tmp_path, "a_normal")] == [names[1], names[0]]
    assert [p.name for p in traces.list_traces(tmp_path, "fb_cov_hea_m1_0060")] == [names[2]]


def test_replay_client_returns_recorded_responses_in_order(scenario):
    second = RESPONSE | {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}
    run = recorded_run(model_calls=[ModelCallRecord(iteration=1, latency_ms=1, response=RESPONSE),
                                    ModelCallRecord(iteration=2, latency_ms=1, response=second)])
    client = traces.replay_client(traces.build_trace(scenario, Settings(), run))
    assert client.model == "claude-haiku-5-5"
    first = client.create(messages=[])
    assert first.content[0].name == "get_accounting_context" and first.usage.input_tokens == 1200
    assert client.create(messages=[]).stop_reason == "end_turn"
    with pytest.raises(RuntimeError, match="exhausted"):
        client.create(messages=[])


def test_replay_settings_keep_recorded_limits_and_never_record():
    recorded = asdict(Settings(mode="live", max_iterations=4, token_budget=900)) | {"removed_option": 1}
    s = traces.replay_settings({"settings": recorded})
    assert (s.mode, s.record_traces, s.max_iterations, s.token_budget) == ("replay", False, 4, 900)
    assert s.model == "claude-haiku-5-5"


def test_compare_runs_identical(scenario):
    recorded = traces.build_trace(scenario, Settings(), recorded_run())["run"]
    assert traces.compare_runs(recorded, recorded_run(mode="replay", duration_ms=1.0)) == []


def test_compare_runs_reports_termination_count_and_field_differences():
    recorded = recorded_run().model_dump(mode="json")
    changed = recorded_run(termination="api_error", tool_calls=[
        ToolCallRecord(iteration=1, name="get_accounting_context", input={}, output="new ctx", is_error=True),
        ToolCallRecord(iteration=2, name="submit_proposal", input={}, output="REJECTED.", is_error=True)])
    assert traces.compare_runs(recorded, changed) == [
        "termination: recorded completed, replayed api_error",
        "tool calls: recorded 1, replayed 2",
        "tool call #1 (get_accounting_context): output, is_error differ",
    ]


def test_changed_inputs_none_when_unchanged(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    assert traces.changed_inputs(trace, scenario) == []


def test_changed_inputs_reports_prompt_tools_and_documents(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    trace["system_prompt"] = "old prompt"
    trace["tools"] = []
    trace["documents"]["D001"] = "0" * 64  # edited
    del trace["documents"]["D002"]  # added since recording
    trace["documents"]["D009"] = "1" * 64  # removed since recording
    assert traces.changed_inputs(trace, scenario) == [
        "system prompt changed since recording (recorded responses came from the old prompt)",
        "tool schemas changed since recording",
        "documents changed, added or removed since recording: D001, D002, D009",
    ]
