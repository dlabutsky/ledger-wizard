"""Unit tests: trace building, storage, listing, replay inputs and run comparison (in-memory books, tmp dirs)."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import good_proposal_dict, submit_script
from ui_support import fake_streamlit, patch_ui, texts

import app
from ledger_wizard import replay as replay_cli
from ledger_wizard import traces, workflow
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import AgentRun, ModelCallRecord, ToolCallRecord
from ledger_wizard.agent.prompts import SYSTEM_PROMPT
from ledger_wizard.agent.tools import TOOL_SCHEMAS, get_accounting_context
from ledger_wizard.config import Settings
from ledger_wizard.traces import recorded_trace_manifest, snapshot_differences

pytestmark = pytest.mark.unit

RESPONSE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "tool_use", "id": "t1", "name": "get_accounting_context", "input": {}}],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 1200, "output_tokens": 40, "cache_read_input_tokens": None},
}


@pytest.fixture
def scenario(books):
    return SimpleNamespace(name="a_normal", context=books.context, documents=books.documents)


def recorded_run(**kw):
    base = dict(
        mode="live",
        model="claude-haiku-5-5",
        started_at="2026-11-30T10:11:12.345678+00:00",
        duration_ms=1500.0,
        termination="completed",
        accepted=True,
        api_calls=1,
        input_tokens=1200,
        output_tokens=40,
        model_calls=[ModelCallRecord(iteration=1, latency_ms=900.5, response=RESPONSE)],
        tool_calls=[ToolCallRecord(iteration=1, name="get_accounting_context", input={}, output="ctx", is_error=False)],
    )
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
    assert len(trace["accounting_context"]) == 64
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
    names = [
        "2026-11-29T09-00-00_a_normal_live.json",
        "2026-11-30T10-00-00_a_normal_live.json",
        "2026-11-30T11-00-00_fb_cov_hea_m1_0060_live.json",
        "2026-11-30T12-00-00_a_normal_extra_live.json",
    ]
    for n in names:
        (tmp_path / n).write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    assert [p.name for p in traces.list_traces(tmp_path)] == sorted(names, reverse=True)
    assert [p.name for p in traces.list_traces(tmp_path, "a_normal")] == [names[1], names[0]]
    assert [p.name for p in traces.list_traces(tmp_path, "fb_cov_hea_m1_0060")] == [names[2]]


def test_replay_client_returns_recorded_responses_in_order(scenario):
    second = RESPONSE | {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"}
    run = recorded_run(
        model_calls=[
            ModelCallRecord(iteration=1, latency_ms=1, response=RESPONSE),
            ModelCallRecord(iteration=2, latency_ms=1, response=second),
        ]
    )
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
    changed = recorded_run(
        termination="api_error",
        tool_calls=[
            ToolCallRecord(iteration=1, name="get_accounting_context", input={}, output="new ctx", is_error=True),
            ToolCallRecord(iteration=2, name="submit_proposal", input={}, output="REJECTED.", is_error=True),
        ],
    )
    assert traces.compare_runs(recorded, changed) == [
        "termination: recorded completed, replayed api_error",
        "tool calls: recorded 1, replayed 2",
        "tool call #1 (get_accounting_context): output, is_error differ",
    ]


def edited(scenario, **changes):
    """A copy of the scenario whose documents/context differ from the recorded ones."""
    docs = [d.model_copy(update={"text": changes[d.doc_id]}) if d.doc_id in changes else d for d in scenario.documents]
    return SimpleNamespace(name=scenario.name, documents=docs, context=changes.get("context", scenario.context))


def test_compatibility_none_when_unchanged(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    assert trace["accounting_context"] == traces.context_hash(scenario)
    assert traces.compatibility_issues(trace, scenario) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d + "\n\n",  # trailing whitespace only: invisible to the model (text is stripped), still a mismatch
        lambda d: d.replace("1,000.00", "1,100.00"),  # material change
    ],
)
def test_compatibility_flags_any_document_change(scenario, change):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    current = edited(scenario, D002=change(scenario.documents[1].text))
    assert traces.compatibility_issues(trace, current) == ["documents changed, added or removed since recording: D002"]


def test_compatibility_flags_added_and_removed_documents(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    del trace["documents"]["D002"]  # added since recording
    trace["documents"]["D009"] = "1" * 64  # removed since recording
    assert traces.compatibility_issues(trace, scenario) == [
        "documents changed, added or removed since recording: D002, D009"
    ]


def test_compatibility_flags_prompt_tools_and_task_message(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    trace["system_prompt"] = "old prompt"
    trace["tools"] = []
    trace["task_message"] = "old task"
    assert traces.compatibility_issues(trace, scenario) == [
        "system prompt changed since recording (recorded responses came from the old prompt)",
        "tool schemas changed since recording",
        "task message changed since recording",
    ]


def test_compatibility_flags_changed_accounting_context(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    ctx = scenario.context.model_copy(update={"policies": ["A different policy."]})  # not in the task message
    assert traces.compatibility_issues(trace, edited(scenario, context=ctx)) == ["accounting context changed"]


def legacy_trace(scenario, context_output):
    """A trace recorded before the context hash existed."""
    calls = (
        []
        if context_output is None
        else [
            ToolCallRecord(iteration=1, name="get_accounting_context", input={}, output=context_output, is_error=False)
        ]
    )
    trace = traces.build_trace(scenario, Settings(), recorded_run(tool_calls=calls))
    del trace["accounting_context"]
    return trace


def test_legacy_trace_context_checked_against_recorded_rendering(scenario):
    rendered = get_accounting_context(scenario.context)
    assert traces.compatibility_issues(legacy_trace(scenario, rendered), scenario) == []
    assert traces.compatibility_issues(legacy_trace(scenario, rendered + "\nold"), scenario) == [
        "accounting context changed (recorded get_accounting_context result differs)"
    ]


def test_legacy_trace_without_context_call_is_not_verifiable(scenario):
    assert traces.compatibility_issues(legacy_trace(scenario, None), scenario) == [
        "accounting context not recorded in this trace; compatibility cannot be verified"
    ]


def test_compatibility_flags_configuration_field_mismatch(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    trace["settings"]["temperature"] = 0.0
    del trace["settings"]["record_traces"]
    assert traces.compatibility_issues(trace, scenario) == [
        "configuration fields differ (not supported now: temperature; not recorded: record_traces)"
    ]
    del trace["settings"]["temperature"]
    assert traces.compatibility_issues(trace, scenario) == [
        "configuration fields differ (not supported now: -; not recorded: record_traces)"
    ]


def test_pre_8_2_traces_without_the_rag_only_settings_stay_compatible(scenario):
    """Regression (10.3 F1): rag_timeout_s / rag_max_retries were added for RAG in 8.2; their absence from the
    accounting traces recorded before made every exact replay diagnostic, although the results were identical."""
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    for name in traces.RAG_ONLY_SETTINGS:
        del trace["settings"][name]
    assert traces.compatibility_issues(trace, scenario) == []
    assert traces.replay_settings(trace).rag_timeout_s == Settings().rag_timeout_s


def test_rag_only_setting_values_do_not_affect_accounting_replay(scenario):
    trace = traces.build_trace(scenario, Settings(rag_timeout_s=5.0, rag_max_retries=3), recorded_run())
    assert traces.compatibility_issues(trace, scenario) == []


def test_the_exemption_is_narrow(scenario):
    trace = traces.build_trace(scenario, Settings(), recorded_run())
    del trace["settings"]["rag_timeout_s"], trace["settings"]["max_tokens"]  # max_tokens shapes the run
    trace["settings"]["rag_temperature"] = 0.0  # unknown, even with a rag_ prefix
    assert traces.compatibility_issues(trace, scenario) == [
        "configuration fields differ (not supported now: rag_temperature; not recorded: max_tokens)"
    ]


def test_the_accounting_client_ignores_the_rag_only_settings(monkeypatch):
    import anthropic

    from ledger_wizard import workflow

    made = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: made.append(kw))
    workflow.make_client("a_normal", Settings(mode="live", rag_timeout_s=1.0, rag_max_retries=7))
    assert made == [{}]  # SDK defaults: the RAG timeout and retries never reach the accounting agent


@pytest.mark.parametrize(
    "compatibility, differences, status",
    [
        ([], [], "exact"),
        ([], ["termination: recorded completed, replayed api_error"], "not_reproduced"),
        (["accounting context changed"], [], "diagnostic"),  # identical results despite incompatible inputs
        (["accounting context changed"], ["tool calls: recorded 1, replayed 2"], "diagnostic"),
    ],
)
def test_replay_status_requires_compatible_inputs_and_identical_results(compatibility, differences, status):
    rep = traces.ReplayReport(
        trace="t",
        recorded_at="",
        recorded_mode="live",
        recorded_model="m",
        compatibility=compatibility,
        differences=differences,
    )
    assert rep.status == status and rep.exact is (status == "exact")


def test_snapshot_differences_name_each_changed_path():
    assert snapshot_differences({"a": 1, "b": [1, 2], "c": {"x": 1}}, {"a": 1, "b": [1, 3], "d": 2}) == [
        "b[1]: 2 != 3",
        "c: missing in the replay",
        "d: added in the replay",
    ]
    assert snapshot_differences([1], [1, 2]) == ["final result: [1] != [1, 2]"]
    assert snapshot_differences({"a": 1}, {"a": 1}) == []


def test_a_changed_financial_result_is_detected_with_unchanged_tool_calls(trace_dir):
    live = workflow.run_scenario(
        "unit",
        Settings(mode="live"),
        client=ScriptedClient(submit_script(good_proposal_dict()), model="claude-haiku-5-5"),
    )
    trace = json.loads(Path(live.trace_path).read_text(encoding="utf-8"))
    assert trace["format"] == 2 and trace["final_result"]["ledger_status"] == "complete"
    assert trace["manifest"]["report"]["kind"] == "accounting_trace" and trace["final_result"]["posted_entries"]
    replay = workflow.replay_trace(Path(live.trace_path)).replay
    assert (replay.final_result, replay.status, replay.provenance["status"]) == (
        "identical",
        "exact",
        "verified_compatible",
    )
    code = next(iter(trace["final_result"]["balances"]))
    trace["final_result"]["balances"][code] = "123.45"  # e.g. a changed posting rule changed a balance
    Path(live.trace_path).write_text(json.dumps(trace), encoding="utf-8")
    replay = workflow.replay_trace(Path(live.trace_path)).replay
    assert replay.differences == [] and replay.final_result == "different" and replay.status == "not_reproduced"
    assert replay.final_result_differences[0].startswith(f"balances.{code}: '123.45' != ")


def test_historical_traces_keep_their_guarantees_and_report_no_snapshot(trace_dir):
    live = workflow.run_scenario(
        "unit",
        Settings(mode="live"),
        client=ScriptedClient(submit_script(good_proposal_dict()), model="claude-haiku-5-5"),
    )
    trace = json.loads(Path(live.trace_path).read_text(encoding="utf-8"))
    old = {k: v for k, v in trace.items() if k not in ("final_result", "manifest")} | {"format": 1}
    Path(live.trace_path).write_text(json.dumps(old), encoding="utf-8")
    replay = workflow.replay_trace(Path(live.trace_path)).replay
    assert (replay.status, replay.final_result, replay.final_result_differences) == ("exact", "unavailable", [])
    assert replay.provenance["recorded_manifest"] == "derived from legacy report fields"
    assert recorded_trace_manifest(old)["recorded"]["model"]["generation"] == "live"
    assert recorded_trace_manifest(trace) == trace["manifest"]
    with pytest.raises(ValueError, match="unsupported trace format 9"):
        Path(live.trace_path).write_text(json.dumps(old | {"format": 9}), encoding="utf-8")
        traces.load_trace(Path(live.trace_path))


def test_a_format_2_trace_without_its_snapshot_is_a_difference(trace_dir, capsys, monkeypatch):
    live = workflow.run_scenario(
        "unit",
        Settings(mode="live"),
        client=ScriptedClient(submit_script(good_proposal_dict()), model="claude-haiku-5-5"),
    )
    trace = json.loads(Path(live.trace_path).read_text(encoding="utf-8"))
    trace["final_result"] = None
    Path(live.trace_path).write_text(json.dumps(trace), encoding="utf-8")
    result = workflow.replay_trace(Path(live.trace_path))
    rep = result.replay
    assert (rep.final_result, rep.status, rep.differences) == ("missing", "not_reproduced", [])
    assert rep.final_result_differences == ["final_result: missing from a format-2 trace"]
    assert (
        "manifest" in trace
        and trace["manifest"]["recorded"]["model"]["inference"]["configured_sdk_max_retries"] == "sdk_default"
    )
    st = fake_streamlit()
    patch_ui(monkeypatch, st=st)
    app.render_trace_info(result)
    assert "snapshot this trace format requires is missing" in texts(st.caption)
    assert replay_cli.FINAL_RESULT["missing"].startswith("MISSING")
