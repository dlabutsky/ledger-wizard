"""Unit tests: Checkpoint 13 replay, provenance and usage-accounting corrections, with fake transports and scripted
responses (no API, no Qdrant).

* replay and parity compare the aggregate citation verdict and answer-level citation problems;
* accounting replay compares a final-result snapshot when the trace has one, and says so when it has none;
* usage reconciles per question and per run, also after a conversion failure; the attempt limit is enforced
  before a call is sent.
"""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import good_proposal_dict
from test_unit_rag import message, tool
from test_unit_rag_eval import (  # noqa: F401
    EMBEDDER,
    RERANKER,
    SCENARIOS,
    FakeLiveClient,
    dataset,
    run,
    stubbed,
)
from test_unit_workflow import scenario, submit_script, trace_dir  # noqa: F401

from ledger_wizard import replay as replay_cli
from ledger_wizard import traces, workflow
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, cli, evaluation
from ledger_wizard.rag.evaluation import (
    InvocationBudget,
    InvocationLimitExceeded,
    RecordingClient,
    RunConfig,
    load_questions,
    recorded_manifest,
    replay_report,
    run_comparison,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.traces import ReplayReport, recorded_trace_manifest, snapshot_differences

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------------- attempt limit and usage


def test_the_attempt_limit_refuses_a_call_before_it_is_sent():
    sent = []
    reply = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
    inner = SimpleNamespace(model="m", create=lambda **r: sent.append(r) or reply)
    rec = RecordingClient(inner, InvocationBudget(1))
    assert rec.create(system="s", messages=[], tools=[]) is reply
    with pytest.raises(InvocationLimitExceeded, match="invocation limit 1 reached; the call was not sent"):
        rec.create(system="s", messages=[], tools=[])
    assert len(sent) == 1 and len(rec.calls) == 1 and rec.refused  # the refused call was neither sent nor recorded


def test_a_live_run_stops_at_the_attempt_limit_as_a_fatal_stop(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=1), FakeLiveClient)
    assert report["stopped"] == "call limit 1 reached before q-none"  # the per-question pre-check stops first
    budget_report, _ = run(
        tmp_path,
        dataset,
        RunConfig(generation="live", max_calls=1, pipeline="agentic", max_llm_calls=1),
        FakeLiveClient,
    )
    assert budget_report["api_calls"] == 1 and budget_report["usage"]["logical_invocations"] == 1


def test_a_refused_call_ends_the_run_as_fatal(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    class Tight(InvocationBudget):
        def __init__(self, limit):
            super().__init__(0)  # simulates a budget used up by calls this question could not foresee

    monkeypatch.setattr(evaluation, "InvocationBudget", Tight)
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=5), FakeLiveClient)
    assert report["stopped"] == "invocation limit 5 reached on q-total" and report["fatal"]
    assert report["questions"][0]["model_calls"] == [] and report["api_calls"] == 0


class Unconvertible:
    """A provider response arrives (and is recorded), but LangChain cannot convert it afterwards."""

    model = "claude-haiku-5-5"

    def create(self, *, system, messages, tools):
        good = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
        return SimpleNamespace(model_dump=lambda mode: good.model_dump(mode=mode))  # no .usage, no .content


def test_usage_reconciles_after_a_conversion_failure(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=6, pipeline="langgraph"), Unconvertible)
    q = report["grading"]["per_question"]["q-total"]
    assert report["questions"][0]["result"]["termination"] == "api_error" and report["fatal"]
    assert (q["usage"]["conversion_failures"], q["input_tokens"]) == (1, 1200)  # counted although not converted
    assert report["usage"]["input_tokens"] == 1200 and report["total_estimated_cost_usd"] == q["cost_usd"] > 0
    assert report["usage"]["incurred_est_cost_usd"] == report["usage"]["est_cost_usd"]


@pytest.mark.parametrize("error", [TimeoutError("timed out"), RuntimeError("529 overloaded")])
def test_failed_requests_are_counted_without_invented_usage(tmp_path, dataset, stubbed, error):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=5), lambda: FakeLiveClient(error))
    u = report["usage"]
    assert (u["failed_requests"], u["usage_unknown_requests"], u["input_tokens"], u["est_cost_usd"]) == (1, 1, 0, 0.0)


# ------------------------------------------------------------------------- citation verdicts in replay


def test_a_changed_aggregate_citation_verdict_is_never_an_exact_replay(tmp_path, dataset, stubbed):  # noqa: F811
    """The restricted-agentic c-injection pattern: an answer with an empty citation list, failed only through an
    answer-level citation problem. Changing that verdict alone must break the exact replay."""
    report, _ = run(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    assert replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["counts"]["exact"] == 2
    entry = next(e for e in report["questions"] if e["result"]["citations"])
    altered = copy.deepcopy(report)
    target = next(e for e in altered["questions"] if e["id"] == entry["id"])
    target["result"] |= {
        "citations": [],
        "citation_problems": ["an answered response must cite at least one source"],
        "citation_state": "failed",
    }
    out = replay_report(altered, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    (q,) = [r for r in out["questions"] if r["id"] == entry["id"]]
    assert q["status"] == "not_reproduced" and "citation_state" in q["differences"][0]
    only_aggregate = copy.deepcopy(report)
    e = next(x for x in only_aggregate["questions"] if x["id"] == entry["id"])
    e["result"]["citation_problems"] = ["changed"]  # individual checks unchanged; only the answer-level verdict
    out = replay_report(only_aggregate, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    assert [r["status"] for r in out["questions"] if r["id"] == entry["id"]] == ["not_reproduced"]
    assert out["usage"]["incurred_now_usd"] == 0.0
    # the fake models report no cache: their revisions are unknown now, so not verified (13.1 F2)
    assert (out["provenance"]["status"], out["provenance"]["unverifiable"]) == (
        "partially_verifiable",
        ["embedding.revision", "reranker.revision"],
    )


def test_a_changed_aggregate_citation_verdict_breaks_behavioural_parity(tmp_path, dataset, stubbed):  # noqa: F811
    native, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)

    def parity(report):
        return evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())

    assert parity(copy.deepcopy(native))["counts"]["behavioural_parity"] == 2
    legacy = copy.deepcopy(native)  # reports before 8.2: no saved aggregate; derived from their own checks
    for e in legacy["questions"]:
        del e["result"]["citation_state"]
    assert parity(legacy)["counts"]["behavioural_parity"] == 2
    for field, value in (("citation_state", "no_citations"), ("citation_problems", ["must cite"])):
        altered = copy.deepcopy(native)
        altered["questions"][0]["result"][field] = value  # individual citation verdicts unchanged
        first = parity(altered)["questions"][0]
        assert (first["behaviour"], first["behaviour_differences"]) == ("different", [field])


def test_reports_before_manifests_are_partially_verifiable_never_filled_in(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
    legacy = {k: v for k, v in report.items() if k != "manifest"} | {"git_commit": "v0.6.0-dirty"}
    legacy["settings"] = {k: v for k, v in legacy["settings"].items() if not k.startswith("rag_")}
    m = recorded_manifest(legacy)
    assert m["legacy"] and m["recorded"]["git"] == {"describe": "v0.6.0-dirty", "dirty": True}
    assert "rag_timeout_s" not in m["recorded"]["model"]["inference"] and m["recorded"]["agent"]["max_searches"] == 5
    out = replay_report(legacy, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    assert out["provenance"]["status"] == "partially_verifiable" and "scenarios" in out["provenance"]["unverifiable"]
    no_git = recorded_manifest(legacy | {"git_commit": None, "config": legacy["config"] | {"rerank": False}})
    assert no_git["recorded"]["git"]["dirty"] is None and no_git["recorded"]["reranker"] is None
    v81 = recorded_manifest(
        legacy
        | {
            "config": {k: v for k, v in legacy["config"].items() if k != "reranker"}
            | {"rerank": "Xenova/ms-marco-MiniLM-L-6-v2"}
        }
    )  # how 8.1 recorded it
    assert v81["recorded"]["retrieval"]["rerank"] is True
    assert v81["recorded"]["reranker"] == {"name": "Xenova/ms-marco-MiniLM-L-6-v2"}


def test_an_incompatible_baseline_manifest_is_refused(tmp_path, dataset, stubbed):  # noqa: F811
    baseline, path = run(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    baseline["manifest"]["recorded"]["prompt_sha256"] = "0" * 64
    Path(path).write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_sha256"):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            lambda p: ExtractiveMockClient(),
            dataset,
            tmp_path / "out",
            baseline=Path(path),
        )


# ------------------------------------------------------------------------- accounting final-result snapshots


def test_snapshot_differences_name_each_changed_path():
    assert snapshot_differences({"a": 1, "b": [1, 2], "c": {"x": 1}}, {"a": 1, "b": [1, 3], "d": 2}) == [
        "b[1]: 2 != 3",
        "c: missing in the replay",
        "d: added in the replay",
    ]
    assert snapshot_differences([1], [1, 2]) == ["final result: [1] != [1, 2]"]
    assert snapshot_differences({"a": 1}, {"a": 1}) == []


def test_a_changed_financial_result_is_detected_with_unchanged_tool_calls(trace_dir):  # noqa: F811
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


def test_historical_traces_keep_their_guarantees_and_report_no_snapshot(trace_dir):  # noqa: F811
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


def test_the_replay_cli_reports_final_result_and_provenance(monkeypatch, capsys):
    rep = ReplayReport(
        trace="t.json",
        recorded_at="2026-12-01",
        recorded_mode="live",
        recorded_model="m",
        compatibility=[],
        differences=[],
        final_result="different",
        final_result_differences=["balances.1000: '1.00' != '2.00'"],
        provenance={"status": "partially_verifiable", "unverifiable": ["scenarios"], "differences": []},
    )
    result = SimpleNamespace(
        replay=rep,
        scenario="unit",
        ledger_status="partial",
        run=SimpleNamespace(termination="completed", model_calls=[1], api_calls=1, input_tokens=1, output_tokens=1),
    )
    monkeypatch.setattr(replay_cli, "replay_trace", lambda path: result)
    assert replay_cli.main(["t.json"]) == 1
    out = capsys.readouterr().out
    assert "final result: DIFFERS from the recorded snapshot\n    - balances.1000: '1.00' != '2.00'" in out
    assert "provenance: partially verifiable (not recorded: scenarios)" in out and "NOT REPRODUCED" in out


# ------------------------------------------------------------------------- CLI analyze


def test_cli_analyze_reanalyzes_saved_reports_offline(tmp_path, dataset, stubbed, capsys):  # noqa: F811
    _, std = run(tmp_path / "a", dataset, RunConfig(), ExtractiveMockClient)
    _, agent = run(tmp_path / "b", dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
    out = tmp_path / "analysis.json"
    assert cli.main(["analyze", f"standard={std}", str(agent), "--dataset", str(dataset), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert (
        printed.startswith("standard: references original, status match")
        and "no annotations" in printed
        and "top-k 5: agentic" in printed
    )
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [r["label"] for r in saved["runs"]] == ["standard", Path(agent).stem]
    assert cli.main(["analyze", str(std), "--dataset", str(dataset)]) == 0
