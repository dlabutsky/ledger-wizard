"""Unit tests: Checkpoint 13.2 corrections from the independent review (scripted clients, synthetic reports and
fake transports; no API, no network).

Durable reports (F2, F15), the bounded judge runner (F3), baseline references (F4), interrupted and refused
invocations (F5, F10), replay trajectories (F6), missing snapshots (F7), duplicate ids (F8), a resilient evaluation
view (F9), undelivered evidence (F11), configured vs observed SDK retries (F12) and the MCP / tracing adapter of the
evaluation runner.
"""

import contextlib
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import good_proposal_dict
from test_unit_app import fake_streamlit, texts
from test_unit_evals import CASES, ann, aset, dataset_file, entry, saved_report, verdict
from test_unit_rag import message, tool
from test_unit_rag_eval import (  # noqa: F401
    EMBEDDER,
    QUESTIONS,
    RERANKER,
    SCENARIOS,
    FakeLiveClient,
    dataset,
    run,
    stubbed,
)
from test_unit_workflow import scenario, submit_script, trace_dir  # noqa: F401

import app
from ledger_wizard import replay as replay_cli
from ledger_wizard import telemetry, workflow
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, cli, evaluation
from ledger_wizard.rag.evals import annotations, judge_runner
from ledger_wizard.rag.evals import dataset as ds
from ledger_wizard.rag.evals.annotations import agreement, check_identity, report_candidates, report_fingerprint
from ledger_wizard.rag.evals.judge import verdict_inconsistency
from ledger_wizard.rag.evals.judge_runner import JudgeConfig, MockJudgeClient, run_judge
from ledger_wizard.rag.evals.metrics import grade
from ledger_wizard.rag.evals.usage import question_usage
from ledger_wizard.rag.evaluation import (
    ClientConfigurationError,
    InvocationBudget,
    PersistenceError,
    RecordingClient,
    RunConfig,
    load_questions,
    new_report_path,
    replay_report,
    run_comparison,
    run_evaluation,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.search import RetrievalResult

pytestmark = pytest.mark.unit
PRICES = {"input_per_mtok": 0.1, "output_per_mtok": 0.5}


class Counting(FakeLiveClient):
    """A live double that counts invocations and exposes SDK retries 0."""

    max_retries = 0
    made = 0

    def create(self, **request):
        type(self).made += 1
        return super().create(**request)


@pytest.fixture(autouse=True)
def fresh_counter():
    Counting.made = 0


# ------------------------------------------------------------------------------------------- F2, F15: persistence


def test_an_unusable_destination_is_refused_before_any_model_invocation(tmp_path, dataset, stubbed):  # noqa: F811
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    with pytest.raises(PersistenceError, match="is not writable.*no model was called"):
        run_evaluation(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(dataset),
            RunConfig(generation="live", max_calls=6),
            Settings(),
            Counting,
            dataset,
            blocker / "out",
        )
    assert Counting.made == 0


def test_a_failing_write_stops_before_the_next_invocation(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    real = evaluation.write_json_atomic
    writes = []

    def flaky(path, data):
        writes.append(path)
        if len(writes) == 2:  # the initial report was written; the first update fails
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(evaluation, "write_json_atomic", flaky)
    with pytest.raises(PersistenceError, match="no further model invocation"):
        run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Counting)
    assert Counting.made == 1  # the second question was never asked
    saved = json.loads(writes[0].read_text(encoding="utf-8"))
    assert saved["status"] == "running" and saved["not_run"] == ["q-total", "q-none"]


def test_reports_are_written_incrementally_and_never_overwrite(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    seen = []
    real = evaluation.write_json_atomic
    monkeypatch.setattr(
        evaluation, "write_json_atomic", lambda path, data: seen.append(len(data["questions"])) or real(path, data)
    )
    report, path = run(tmp_path, dataset)
    assert seen == [0, 1, 2, 2] and report["status"] == "complete" and report["not_run"] == []
    assert not list(path.parent.glob("*.tmp"))
    first = new_report_path(tmp_path, "same.json")
    first.write_text("{}", encoding="utf-8")
    assert new_report_path(tmp_path, "same.json").name == "same-1.json"


def test_an_interruption_keeps_completed_and_running_questions(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    calls, real = [], evaluation.answer

    def second_interrupted(*args, **options):
        calls.append(1)
        if len(calls) == 2:
            options["model_client"].create(system="s", messages=[], tools=[])  # the response arrived, then interrupted
            raise KeyboardInterrupt
        return real(*args, **options)

    monkeypatch.setattr(evaluation, "answer", second_interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Counting)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert [q["id"] for q in saved["questions"]] == ["q-total", "q-none"] and saved["not_run"] == []
    assert saved["status"] == "interrupted" and saved["questions"][1]["result"]["failure"]["category"] == "interrupted"
    assert saved["usage"]["provider_responses"] == 2 and saved["invocation_budget"]["used"] == 2


def test_a_comparison_summary_survives_an_interruption(tmp_path, dataset, stubbed):  # noqa: F811
    def factory(pipeline):
        if pipeline == "agentic":
            raise KeyboardInterrupt
        return ExtractiveMockClient()

    with pytest.raises(KeyboardInterrupt):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            factory,
            dataset,
            tmp_path / "out",
        )
    (summary_path,) = (tmp_path / "out").glob("*_rag_compare.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted" and summary["stopped"].startswith("interrupted: KeyboardInterrupt")
    assert [r.get("not_run", "ran")[:11] for r in summary["runs"]] == [
        "ran",
        "interrupted",
        "interrupted",
        "interrupted",
    ]


def test_comparison_persistence_failures(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(PersistenceError):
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
            blocker / "out",
        )
    real = evaluation.write_json_atomic

    def no_interrupted_summary(path, data):
        if "runs" in data and data.get("status") == "interrupted":
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(evaluation, "write_json_atomic", no_interrupted_summary)
    with pytest.raises(KeyboardInterrupt):  # the original exception wins over the failed final write
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            lambda p: (_ for _ in ()).throw(KeyboardInterrupt),
            dataset,
            tmp_path / "out2",
        )


# ------------------------------------------------------------------------------------------- F4: baseline references


class History:
    def __init__(self, commits=None):
        self.commits = commits or {}

    def by_sha256(self, digest):
        return None

    def at_commit(self, commit):
        return self.commits.get(commit)


def test_a_baseline_is_graded_only_with_its_own_references(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    baseline, path = run(tmp_path, dataset)
    summary, _ = run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(max_calls=0),
        Settings(),
        lambda p: ExtractiveMockClient(),
        dataset,
        tmp_path / "cmp",
        baseline=path,
    )
    assert summary["baseline_references"]["status"] == "original" and summary["runs"][0]["references"] == "original"
    changed = tmp_path / "changed.json"
    data = json.loads(dataset.read_text(encoding="utf-8"))
    data["questions"][0]["acceptable_statuses"] = ["insufficient_evidence"]  # same ids and texts, other references
    changed.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="not compatible: dataset.sha256"):  # a recorded fingerprint refuses it
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(changed),
            RunConfig(max_calls=0),
            Settings(),
            lambda p: ExtractiveMockClient(),
            changed,
            tmp_path / "cmp2",
            baseline=path,
        )
    # the reviewed case: a baseline without a fingerprint (like the 8.1 report) and a changed dataset
    legacy = {k: v for k, v in baseline.items() if k not in ("manifest", "dataset_sha256")} | {"git_commit": "c1"}
    old = tmp_path / "legacy_rag_eval.json"
    old.write_text(json.dumps(legacy), encoding="utf-8")
    original = dataset.read_text(encoding="utf-8")
    monkeypatch.setattr(evaluation, "GitHistory", lambda path: History(commits={"c1": original}))
    recovered, _ = run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(changed),
        RunConfig(max_calls=0),
        Settings(),
        lambda p: ExtractiveMockClient(),
        changed,
        tmp_path / "cmp3",
        baseline=old,
    )
    assert recovered["baseline_references"]["status"] == "original_via_recorded_commit"
    assert recovered["runs"][0]["summary"]["status_acceptable"] == 2  # graded with its own references, not changed
    monkeypatch.setattr(evaluation, "GitHistory", lambda path: History())
    unknown, _ = run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(changed),
        RunConfig(max_calls=0),
        Settings(),
        lambda p: ExtractiveMockClient(),
        changed,
        tmp_path / "cmp4",
        baseline=old,
    )
    assert unknown["runs"][0]["references"] == "unverifiable"  # labelled, never presented as the original


# ------------------------------------------------------------------------------------------- F5, F10: invocations


def test_an_in_flight_interruption_is_recorded_as_unknown_usage():
    def cut(**request):
        raise KeyboardInterrupt

    rec = RecordingClient(SimpleNamespace(model="m", create=cut))
    with pytest.raises(KeyboardInterrupt):
        rec.create(system="s", messages=[], tools=[])
    assert rec.calls[0]["interrupted"] == "KeyboardInterrupt"
    calls = [
        {"response": {"usage": {"input_tokens": 10, "output_tokens": 1}}},
        rec.calls[0],
        {"error": "x"},
        {"response": {"usage": None}},
        {"request": {}},
    ]
    u = question_usage({"model_calls": calls, "result": {}, "refused_invocations": 1}, PRICES, "live")
    assert (
        u["provider_responses"],
        u["failed_requests"],
        u["interrupted_requests"],
        u["responses_without_usage"],
        u["usage_unknown_requests"],
        u["refused_invocations"],
    ) == (2, 1, 2, 1, 4, 1)
    assert u["logical_invocations"] == u["provider_responses"] + u["failed_requests"] + u["interrupted_requests"]


def test_a_refused_invocation_is_not_a_conversion_failure():
    last = [{"response": {"usage": {"input_tokens": 10, "output_tokens": 1}}}]
    refused = {"termination": "api_error", "error": "generation failed: InvocationLimitExceeded: invocation limit 1"}
    assert question_usage({"model_calls": last, "result": refused}, PRICES, "live")["conversion_failures"] == 0
    category = {"failure": {"category": "invocation_limit", "stage": "after_provider_response"}}
    assert question_usage({"model_calls": last, "result": category}, PRICES, "live")["conversion_failures"] == 0


# ------------------------------------------------------------------------------------------- F6: trajectories


@pytest.mark.parametrize("config", [RunConfig(), RunConfig(pipeline="agentic")])
def test_replay_reports_a_separate_trajectory_verdict(tmp_path, dataset, stubbed, config):  # noqa: F811
    report, _ = run(
        tmp_path, dataset, config, agentic.AgenticMockClient if config.pipeline == "agentic" else ExtractiveMockClient
    )
    plain = replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    assert plain["trajectory_counts"] == {"identical": 2, "different": 0, "partially_comparable": 0}
    changed = copy.deepcopy(report)
    target = changed["questions"][0]["result"]
    target["context"]["sources"] = target["context"]["sources"][:1]  # a metric input, not part of the request check
    if config.pipeline == "agentic":
        target["searches"][0]["delivered"] = []
    out = replay_report(changed, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["questions"][0]
    assert out["trajectory"] == "different" and "context" in out["trajectory_differences"]
    assert out["status"] in ("exact", "diagnostic", "not_reproduced")  # the request/result verdict stays separate


def test_historical_trajectories_are_compared_only_on_recorded_fields(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)
    old = copy.deepcopy(report)
    for e in old["questions"]:
        del e["result"]["undelivered"], e["result"]["tool_calls"]
        for s in e["result"]["searches"]:
            s.pop("undelivered", None)
    out = replay_report(old, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["questions"][0]
    assert out["trajectory"] == "partially_comparable"
    assert out["trajectory_not_recorded"] == ["undelivered", "tool_calls"]
    fewer = copy.deepcopy(report)
    fewer["questions"][0]["result"]["searches"] = fewer["questions"][0]["result"]["searches"][:1]
    assert replay_report(fewer, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["questions"][0][
        "trajectory_differences"
    ] == ["searches"]


# ------------------------------------------------------------------------------------------- F7: snapshots


def test_a_format_2_trace_without_its_snapshot_is_a_difference(trace_dir, capsys, monkeypatch):  # noqa: F811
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
    monkeypatch.setattr(app, "st", st)
    app.render_trace_info(result)
    assert "snapshot this trace format requires is missing" in texts(st.caption)
    assert replay_cli.FINAL_RESULT["missing"].startswith("MISSING")


# ------------------------------------------------------------------------------------------- F8: duplicate ids


def test_duplicate_question_ids_are_refused_everywhere(tmp_path, dataset, stubbed):  # noqa: F811
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps({"questions": QUESTIONS + QUESTIONS[:1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="repeats question ids: q-total"):
        load_questions(dup)
    with pytest.raises(ValueError, match="repeats question ids"):
        ds.load_references(dup)
    twice = load_questions(dataset) + load_questions(dataset)[:1]
    with pytest.raises(ValueError, match="duplicate question ids in the question set: q-total"):
        run_evaluation(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            twice,
            RunConfig(),
            Settings(),
            ExtractiveMockClient,
            dataset,
            tmp_path / "out",
        )
    with pytest.raises(ValueError, match="duplicate question ids"):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            twice,
            RunConfig(),
            Settings(),
            lambda p: ExtractiveMockClient(),
            dataset,
            tmp_path / "out",
        )
    with pytest.raises(ValueError, match="duplicate question ids in the graded entries: q1"):
        grade([entry(), entry()], {"q1": {"acceptable_statuses": [], "expected_sources": []}})
    assert not (tmp_path / "out").exists()  # refused before anything was written or asked


# ------------------------------------------------------------------------------------------- F9: resilient view


@pytest.fixture
def view(monkeypatch, tmp_path):
    st = fake_streamlit()
    st.multiselect.side_effect = lambda label, options, default, **kw: list(options)
    st.selectbox.side_effect = lambda label, options, **kw: options[0]
    st.checkbox.return_value = False
    monkeypatch.setattr(app, "st", st)
    monkeypatch.setenv("LEDGERWIZARD_EVAL_DIR", str(tmp_path / "rag_eval"))
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    monkeypatch.setattr(app, "DATASET", dataset_file(tmp_path))
    monkeypatch.setattr(app, "GitHistory", lambda: None)
    return SimpleNamespace(st=st, root=tmp_path)


def test_malformed_files_are_named_and_skipped(view):
    base = view.root / "rag_eval"
    (base / "annotations").mkdir(parents=True)
    (base / "decisions").mkdir()
    (base / "a_live_rag_eval.json").write_text(json.dumps(saved_report(entry())), encoding="utf-8")
    (base / "b_live_rag_eval.json").write_text('{"questions": [', encoding="utf-8")  # truncated
    (base / "c_live_rag_eval.json").write_text('{"questions": []}', encoding="utf-8")  # no config / settings
    (base / "annotations" / "bad.json").write_text("{", encoding="utf-8")
    (base / "annotations" / "ok.json").write_text(
        aset("assistant_review", ann("q1"), report="a_live_rag_eval.json").model_dump_json(), encoding="utf-8"
    )
    (base / "decisions" / "bad.json").write_text('{"decision": "maybe"}', encoding="utf-8")
    spans = view.root / "telemetry"
    spans.mkdir()
    good = {
        "name": "invoke_workflow standard_rag",
        "trace_id": "t" * 32,
        "span_id": "a" * 16,
        "parent_id": None,
        "kind": "internal",
        "start_ns": 0,
        "end_ns": 1_000_000,
        "duration_ms": 1.0,
        "status": "unset",
        "attributes": {"ledgerwizard.recorded_usage.input_tokens": 5},
        "events": [],
        "links": [],
    }
    (spans / "s.jsonl").write_text(json.dumps(good) + '\n{"name": "cut', encoding="utf-8")
    app.render_evals()
    warnings = texts(view.st.warning)
    assert "Could not read b_live_rag_eval.json: JSONDecodeError" in warnings
    assert "Could not read c_live_rag_eval.json: KeyError" in warnings and "Could not read bad.json" in warnings
    assert "Could not read decision file bad.json: ValidationError" in warnings
    assert "Skipped a malformed span record: s.jsonl line 2" in warnings
    tables = [c.args[0] for c in view.st.dataframe.call_args_list]
    assert any(t and t[0].get("Run") == "a_live" for t in tables)  # the valid report still renders
    timeline = next(t for t in tables if t and "Span" in t[0])
    assert timeline[0]["Details"] == "recorded_input_tokens=5"  # recorded usage is labelled apart
    with pytest.raises(json.JSONDecodeError):
        annotations.load_annotation_dir(base / "annotations")  # without an error list it still raises
    with pytest.raises(json.JSONDecodeError):
        telemetry.load_spans(spans / "s.jsonl")


# ------------------------------------------------------------------------------------------- F11: search kinds


def test_new_but_undelivered_evidence_is_counted_apart():
    searches = [
        {"status": "retrieved", "retrieval": None, "delivered": [], "undelivered": ["S1", "S2"]},
        {"status": "retrieved", "retrieval": None, "delivered": [], "undelivered": []},
        {"status": "repeated", "retrieval": None, "delivered": []},
    ]
    g = grade([entry(searches=searches)], {"q1": {"acceptable_statuses": ["answered"], "expected_sources": []}})
    m = g["summary"]["metrics"]
    assert m["searches_with_undelivered_evidence"] == {"n": 1, "of": 2, "rate": 0.5}
    assert m["searches_without_new_evidence"] == {"n": 1, "of": 2, "rate": 0.5}
    assert m["repeated_searches"] == {"n": 1, "of": 3, "rate": 0.333}


# ------------------------------------------------------------------------------------------- F12: SDK retries


def test_an_incompatible_client_is_recorded_before_it_is_refused(tmp_path, dataset, stubbed):  # noqa: F811
    class Two(FakeLiveClient):
        max_retries = 2

    with pytest.raises(ClientConfigurationError):
        run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Two)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert saved["transport"]["sdk_max_retries"] == 2 and saved["transport"]["basis"] == "observed on the SDK client"
    assert saved["stopped"].startswith("refused: live evaluation requires SDK retries 0") and saved["fatal"]
    inference = saved["manifest"]["recorded"]["model"]["inference"]
    assert (inference["configured_sdk_max_retries"], inference["observed_sdk_max_retries"]) == (0, 2)


# ------------------------------------------------------------------------------------------- MCP / tracing adapter


class FakeBackend:
    """A non-default retrieval backend (as MCP would be) serving the stubbed hits."""

    name = "fake (test)"

    def __init__(self, hits):
        self.calls, self.hits = [], hits
        self.expected = SimpleNamespace(mode="hybrid", top_k=5, candidates=20, rrf_k=60, reranker="fake-reranker")

    def preflight(self):
        return ""

    def search(self, query, doc_type):
        self.calls.append({"query": query})
        return RetrievalResult("hybrid", True, self.hits, len(self.hits), {"retrieval": 1.0, "total": 1.0})


def test_the_runner_accepts_another_retrieval_backend_for_langgraph(tmp_path, dataset, stubbed):  # noqa: F811
    opened = []

    @contextlib.contextmanager
    def backend(scenario):
        opened.append(scenario.name)
        yield FakeBackend(stubbed.hits)

    report, _ = run_evaluation(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(pipeline="langgraph", retrieval="mcp"),
        Settings(),
        agentic.AgenticMockClient,
        dataset,
        tmp_path / "out",
        retrieval_backend=backend,
        extra={"telemetry": {"spans_file": "x.jsonl"}},
    )
    assert opened == ["s1", "s1"] and report["questions"][0]["result"]["retrieval_backend"] == "fake (test)"
    assert report["manifest"]["recorded"]["retrieval"]["transport"] == "mcp" and report["telemetry"]
    with pytest.raises(ValueError, match="LangGraph pipeline only"):
        run_evaluation(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            ExtractiveMockClient,
            dataset,
            tmp_path / "out",
            retrieval_backend=backend,
        )


@pytest.fixture
def cli_paths(tmp_path, monkeypatch, dataset):  # noqa: F811
    monkeypatch.setattr(cli, "_index", lambda scenarios: ("qdrant", EMBEDDER, SCENARIOS))
    monkeypatch.setattr(cli, "load_reranker", lambda: RERANKER)
    monkeypatch.setattr(cli, "default_telemetry_dir", lambda: tmp_path / "telemetry")
    return SimpleNamespace(root=tmp_path, dataset=dataset)


def test_cli_mcp_retrieval_and_tracing(cli_paths, monkeypatch, stubbed, capsys):  # noqa: F811
    seen = {}

    def fake_run(
        client, embedder, reranker, scenarios, questions, config, settings, make_client, dataset, out_dir, **kw
    ):
        seen.update(kw, config=config, traced=telemetry.enabled())
        return {
            "questions": [],
            "api_calls": 0,
            "total_estimated_cost_usd": 0.0,
            "stopped": "",
            "grading": grade([], {}),
        }, Path("r.json")

    monkeypatch.setattr(cli, "run_evaluation", fake_run)
    args = ["run", "--pipeline", "langgraph", "--retrieval", "mcp", "--trace", "--dataset", str(cli_paths.dataset)]
    assert cli.main(args) == 0 and seen["traced"] and not telemetry.enabled()
    assert seen["config"].retrieval == "mcp" and seen["extra"]["telemetry"]["spans_file"].endswith("_eval_spans.jsonl")
    mcp = seen["retrieval_backend"](SCENARIOS["s1"])
    assert mcp.name == "mcp (stdio)" and mcp.expected.top_k == 5 and mcp.expected.index == "memory"
    assert cli.main(["run", "--retrieval", "mcp", "--dataset", str(cli_paths.dataset)]) == 2
    assert "--retrieval mcp needs --pipeline langgraph" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------- F3: judge runner


def judge_inputs(tmp_path):
    """Two saved reports over one dataset: 3 answered candidates and 1 without a model answer."""
    data = dataset_file(tmp_path)
    sha = ds.sha256_text(data.read_text(encoding="utf-8"))
    no_answer = entry("q2", answer=None, decided_by="error", outcome="retrieval_failed", citations=[])
    one = saved_report(entry(), no_answer) | {"dataset_sha256": sha}
    two = saved_report(
        entry(), entry("q2", answer={"status": "insufficient_evidence", "answer": "n/a"}, citations=[])
    ) | {"dataset_sha256": sha}
    paths = []
    for name, rep in (("one.json", one), ("two.json", two)):
        (tmp_path / name).write_text(json.dumps(rep), encoding="utf-8")
        paths.append((name.split(".")[0], tmp_path / name))
    return data, paths


class ScriptedJudge:
    """A live judge double: scripted responses (dicts) or exceptions, SDK retries 0."""

    model = "claude-haiku-5-5"
    max_retries = 0

    def __init__(self, script):
        self.script = script

    def create(self, **request):
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return ScriptedClient([item], model=self.model).create()


def live_config(**kw):
    return JudgeConfig(
        **({"model": "claude-haiku-5-5", "generation": "live", "max_calls": 10, "max_cost_usd": 1.0} | kw)
    )


def test_the_mock_judge_runs_every_eligible_candidate_and_skips_the_rest(tmp_path):
    data, paths = judge_inputs(tmp_path)
    report, path = run_judge(paths, data, JudgeConfig(), Settings(), MockJudgeClient, tmp_path / "out")
    assert [r["status"] for r in report["results"]] == ["verdict"] * 3 and report["status"] == "complete"
    assert report["skipped"] == [
        {
            "report": "one.json",
            "id": "q2",
            "reason": "no recorded model answer (outcome retrieval_failed, decided by error)",
        }
    ]
    assert report["judge"]["rubric_version"] == "judge-v3" and report["inputs"][0]["references"]["status"] == "original"
    assert report["usage"]["est_cost_usd"] == 0.0 and report["manifest"]["report"]["kind"] == "judge_run"
    sets = [annotations.AnnotationSet.model_validate(s) for s in report["annotation_sets"]]
    assert [s.evaluator.type for s in sets] == ["llm_judge", "llm_judge"]
    rep_one = json.loads(paths[0][1].read_text(encoding="utf-8"))
    identity = check_identity(sets[0], report_candidates(rep_one), report_fingerprint(paths[0][1]))
    assert identity["status"] == "verified"  # tied to the actual candidates and report file
    abstain = next(r for r in report["results"] if r["candidate_status"] == "insufficient_evidence")
    assert abstain["verdict"]["abstention"] == "appropriate" and abstain["verdict"]["correctness"] == "not_assessable"
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == report["results"]
    reviewer = aset("assistant_review", ann("q1"), report="one.json")
    assert agreement(reviewer, sets[0])["identity"] == "partially_verifiable"  # the reviewer recorded no fingerprints


def test_one_global_budget_covers_every_report(tmp_path):
    data, paths = judge_inputs(tmp_path)
    report, _ = run_judge(paths, data, JudgeConfig(max_calls=2), Settings(), MockJudgeClient, tmp_path / "out")
    assert len(report["results"]) == 2 and report["stopped"] == "invocation limit 2 reached before two.json#q2"
    assert report["not_run"] == ["two.json#q2"] and report["invocation_budget"]["remaining"] == 0


def test_the_estimated_cost_limit_stops_before_the_call(tmp_path):
    data, paths = judge_inputs(tmp_path)
    judge = ScriptedJudge([verdict()])
    report, _ = run_judge(paths, data, live_config(max_cost_usd=1e-9), Settings(), lambda: judge, tmp_path / "out")
    assert report["results"] == [] and report["stopped"].startswith("estimated cost limit $1e-09 would be exceeded")
    assert len(judge.script) == 1  # nothing was sent


def test_live_judging_requires_zero_retries(tmp_path):
    data, paths = judge_inputs(tmp_path)
    with pytest.raises(ClientConfigurationError, match="requires SDK retries 0"):
        run_judge(paths, data, live_config(sdk_max_retries=1), Settings(), MockJudgeClient, tmp_path / "out")
    retrying = ScriptedJudge([verdict()])
    retrying.max_retries = 2
    with pytest.raises(ClientConfigurationError):
        run_judge(paths, data, live_config(), Settings(), lambda: retrying, tmp_path / "out")
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert saved["transport"]["sdk_max_retries"] == 2 and saved["results"] == [] and len(retrying.script) == 1


def test_judge_failures_are_recorded_and_classified(tmp_path):
    data, paths = judge_inputs(tmp_path)
    script = [verdict(correctness="mostly"), CASES["correct"], verdict(), TimeoutError("judge timed out")]
    report, _ = run_judge(paths, data, live_config(), Settings(), lambda: ScriptedJudge(script), tmp_path / "out")
    statuses = [(r["status"], r["error_category"]) for r in report["results"]]
    assert statuses == [
        ("invalid_response", "invalid_response"),
        ("verdict", None),
        ("invalid_response", "invalid_response"),
    ]  # an inconsistent verdict is invalid too
    assert report["results"][2]["error"] == (
        "inconsistent verdict: no abstention judgement for a insufficient_evidence candidate"
    )
    assert report["results"][0]["usage"]["input_tokens"] == 1200  # usage of an invalid response is kept
    assert report["stopped"] == "" and report["status"] == "complete"
    failing = [CASES["correct"], TimeoutError("judge timed out")]
    stopped, _ = run_judge(paths, data, live_config(), Settings(), lambda: ScriptedJudge(failing), tmp_path / "out2")
    assert stopped["fatal"] and stopped["stopped"].startswith("provider failure on two.json#q1")
    assert (
        stopped["results"][-1]["usage"]["failed_requests"] == 1 and stopped["results"][-1]["usage"]["input_tokens"] == 0
    )  # unknown, not invented


def test_an_interrupted_judge_run_keeps_its_verdicts_and_the_running_exchange(tmp_path):
    data, paths = judge_inputs(tmp_path)
    judge = ScriptedJudge([CASES["correct"], KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        run_judge(paths, data, live_config(), Settings(), lambda: judge, tmp_path / "out")
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert [r["status"] for r in saved["results"]] == ["verdict", "interrupted"]
    assert saved["results"][1]["model_calls"][0]["interrupted"] == "KeyboardInterrupt"
    assert saved["status"] == "interrupted" and saved["not_run"] == ["two.json#q2"]
    assert len(saved["annotation_sets"]) == 1 and saved["usage"]["interrupted_requests"] == 1


def test_integration_failures_and_refusals_stop_the_judge(tmp_path, monkeypatch):
    data, paths = judge_inputs(tmp_path)

    def broken(*a, **k):
        raise AttributeError("unexpected response object")

    monkeypatch.setattr(judge_runner, "judge_answer", broken)
    report, _ = run_judge(paths, data, JudgeConfig(), Settings(), MockJudgeClient, tmp_path / "out")
    assert report["results"][0]["status"] == "integration_failure" and report["fatal"]
    monkeypatch.undo()

    class Refusing(InvocationBudget):
        @property
        def remaining(self):
            return 1

        def take(self):
            raise evaluation.InvocationLimitExceeded("invocation limit 1 reached; the call was not sent")

    monkeypatch.setattr(judge_runner, "InvocationBudget", Refusing)
    report, _ = run_judge(paths, data, JudgeConfig(), Settings(), MockJudgeClient, tmp_path / "out2")
    assert report["results"][0]["status"] == "refused" and report["results"][0]["model_calls"] == []
    assert report["results"][0]["usage"]["refused_invocations"] == 1


def test_judge_runs_refuse_unusable_destinations_and_changed_references(tmp_path, monkeypatch):
    data, paths = judge_inputs(tmp_path)
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    judge = ScriptedJudge([CASES["correct"]])
    with pytest.raises(PersistenceError, match="no model was called"):
        run_judge(paths, data, live_config(), Settings(), lambda: judge, blocker / "out")
    changed = dataset_file(tmp_path, q1={"expected_answer": "EUR 900"})
    with pytest.raises(ds.ReferenceMismatch):
        run_judge(paths, changed, live_config(), Settings(), lambda: judge, tmp_path / "out")
    assert len(judge.script) == 1
    real = evaluation.write_json_atomic
    writes = []

    def flaky(path, d):
        writes.append(1)
        if len(writes) == 2:
            raise OSError("disk full")
        real(path, d)

    monkeypatch.setattr(judge_runner, "write_json_atomic", flaky)
    with pytest.raises(PersistenceError, match="no further invocation"):
        run_judge(paths, dataset_file(tmp_path), JudgeConfig(), Settings(), MockJudgeClient, tmp_path / "out3")


def test_verdicts_must_fit_the_candidate_status():
    v = annotations.Annotation  # noqa: F841  (the verdict model is the judge's own)
    from ledger_wizard.rag.evals.judge import JudgeVerdict

    answered_abstention = JudgeVerdict(
        correctness="correct",
        completeness="complete",
        evidence_support="supported",
        abstention="appropriate",
        explanation="x",
    )
    assert verdict_inconsistency(answered_abstention, "answered").startswith("inconsistent verdict: abstention")
    silent = answered_abstention.model_copy(update={"abstention": "not_applicable"})
    assert verdict_inconsistency(silent, "conflicting_evidence").endswith("for a conflicting_evidence candidate")
    assert verdict_inconsistency(silent, "answered") is None


def test_cli_judge(tmp_path, monkeypatch, capsys):
    data, paths = judge_inputs(tmp_path)
    monkeypatch.setattr(cli, "LiveClient", lambda *a, **k: pytest.fail("no live client without authorization"))
    base = ["judge", f"one={paths[0][1]}", str(paths[1][1]), "--dataset", str(data), "--out-dir", str(tmp_path / "o")]
    assert cli.main(base + ["--live"]) == 2
    assert "add --authorize-live-api-calls" in capsys.readouterr().err
    assert cli.main(base + ["--ids", "q1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("judge mock-judge (mock): 2 verdict(s), 0 invalid response(s)") and "report: " in out
    (tmp_path / "other").mkdir()
    changed = dataset_file(tmp_path / "other", q1={"expected_answer": "EUR 900"})
    assert cli.main(["judge", str(paths[0][1]), "--dataset", str(changed)]) == 2
    made = []

    def fake_live(settings, timeout_s, max_retries):
        made.append((settings.model, timeout_s, max_retries))
        return ScriptedJudge([TimeoutError("slow")])

    monkeypatch.setattr(cli, "LiveClient", fake_live)
    assert cli.main(base + ["--live", "--authorize-live-api-calls", "--judge-model", "claude-haiku-5-5"]) == 1
    assert made == [("claude-haiku-5-5", 60.0, 0)]
    assert "stopped: provider failure" in capsys.readouterr().out
    message(tool({}))  # keep the shared helper import used


def test_defence_in_depth_for_baselines_and_partial_records(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    baseline, _ = run(tmp_path, dataset)
    changed = tmp_path / "changed.json"
    data = json.loads(dataset.read_text(encoding="utf-8"))
    data["questions"][0]["acceptable_statuses"] = ["insufficient_evidence"]
    changed.write_text(json.dumps(data), encoding="utf-8")
    odd = copy.deepcopy(baseline)
    odd["manifest"]["recorded"]["dataset"] = {}  # the manifest lost its fingerprint; the report field still has it
    path = tmp_path / "odd_rag_eval.json"
    path.write_text(json.dumps(odd), encoding="utf-8")
    monkeypatch.setattr(evaluation, "GitHistory", lambda p: History())
    with pytest.raises(ValueError, match="not compatible: the reference dataset changed"):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            load_questions(changed),
            RunConfig(max_calls=0),
            Settings(),
            lambda p: ExtractiveMockClient(),
            changed,
            tmp_path / "cmp",
            baseline=path,
        )
    bare = {"outcome": "answered", "termination": "submitted"}  # a record without retrieval or context fields
    out = evaluation.compare_trajectories(bare, bare | {"retrieval": None, "context": None})
    assert out == {
        "trajectory": "partially_comparable",
        "trajectory_differences": [],
        "trajectory_not_recorded": ["retrieval_hits", "context"],
    }
    spans = tmp_path / "s.jsonl"
    spans.write_text('{"name": "a"}\n\n{"name": "b"}\n', encoding="utf-8")
    assert [s["name"] for s in telemetry.load_spans(spans, [])] == ["a", "b"]
