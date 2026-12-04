"""Unit tests: the RAG evaluation runner (run, grade, replay, revalidate) and its CLI.

Retrieval is stubbed (in-memory hits); models are the extractive mock or recording fakes. No API, no Qdrant.
"""

import json
from pathlib import Path as Path_
from types import SimpleNamespace

import pytest
from test_unit_rag import INVOICE, SCENARIO, STATEMENT, message, ranked, tool

from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, cli, evaluation, pipeline
from ledger_wizard.rag.evaluation import (
    Question,
    RecordingClient,
    ReplayClient,
    RunConfig,
    grade,
    load_questions,
    load_references,
    replay_report,
    revalidate_report,
    run_evaluation,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.search import RetrievalResult

pytestmark = pytest.mark.unit

QUESTIONS = [
    {
        "id": "q-total",
        "scenario": "s1",
        "category": "identifier_amount",
        "question": "What is the total due?",
        "acceptable_statuses": ["answered"],
        "expected_answer": "SECRET-REFERENCE EUR 800.00",
        "expected_sources": ["D001"],
    },
    {
        "id": "q-none",
        "scenario": "s1",
        "category": "no_answer",
        "question": "Who approved payroll?",
        "acceptable_statuses": ["insufficient_evidence"],
        "expected_answer": "SECRET-REFERENCE not stated",
        "expected_sources": [],
    },
]


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    return path


@pytest.fixture
def stubbed(monkeypatch):
    env = SimpleNamespace(hits=[ranked("D001", 0, len(INVOICE), 1), ranked("D003", 0, len(STATEMENT), 2)])

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        return RetrievalResult(mode, reranker is not None, env.hits, len(env.hits), {"retrieval": 1.0, "total": 1.0})

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    monkeypatch.setattr(agentic, "retrieve", fake_retrieve)
    monkeypatch.setattr(agentic, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(evaluation, "git_commit", lambda: "abc1234")
    return env


SCENARIOS = {"s1": SCENARIO}
EMBEDDER = SimpleNamespace(model_name="fake-bge")
RERANKER = SimpleNamespace(model_name="fake-reranker")


class FakeLiveClient:
    """A 'live' client double: records nothing itself, answers with usage like the API would."""

    model = "claude-haiku-5-5"

    def __init__(self, error=None):
        self.error = error

    def create(self, *, system, messages, tools):
        if self.error:
            raise self.error
        return message(tool({"status": "insufficient_evidence", "answer": "not stated", "citations": []}))


def run(tmp_path, dataset, config=RunConfig(), factory=ExtractiveMockClient, questions=None):
    return run_evaluation(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        questions or load_questions(dataset),
        config,
        Settings(),
        factory,
        dataset,
        tmp_path / "out",
    )


# ------------------------------------------------------------------------ dataset


def test_generation_only_sees_questions_and_grading_loads_references(dataset):
    assert load_questions(dataset) == [
        Question("q-total", "s1", "identifier_amount", "What is the total due?"),
        Question("q-none", "s1", "no_answer", "Who approved payroll?"),
    ]
    assert load_references(dataset)["q-total"] == {
        "acceptable_statuses": ["answered"],
        "expected_answer": "SECRET-REFERENCE EUR 800.00",
        "expected_sources": ["D001"],
    }
    assert evaluation.DATASET.parts[-2:] == ("evaluation", "rag_questions.json")


def test_git_commit(monkeypatch):
    monkeypatch.setattr(evaluation.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="d2c6dca-dirty\n"))
    assert evaluation.git_commit() == "d2c6dca-dirty"

    def fail(*a, **k):
        raise OSError("git not installed")

    monkeypatch.setattr(evaluation.subprocess, "run", fail)
    assert evaluation.git_commit() == "unknown"


def test_default_out_dir_is_outside_the_repository():
    assert evaluation.default_out_dir().parts[-2:] == (".ledgerwizard", "rag_eval")


# -------------------------------------------------------------------- recording


def test_recording_client_keeps_request_and_raw_response_or_error():
    rec = RecordingClient(FakeLiveClient())
    rec.create(system="s", messages=[{"role": "user", "content": "q"}], tools=[{"name": "t"}])
    (call,) = rec.calls
    assert call["request"] == {"system": "s", "messages": [{"role": "user", "content": "q"}], "tools": [{"name": "t"}]}
    assert call["response"]["usage"]["input_tokens"] == 1200 and rec.model == "claude-haiku-5-5"
    failing = RecordingClient(FakeLiveClient(error=TimeoutError("slow")))
    with pytest.raises(TimeoutError):
        failing.create(system="s", messages=[], tools=[])
    assert failing.calls[0]["error"] == "TimeoutError: slow" and "response" not in failing.calls[0]


def test_replay_client_returns_recorded_calls_in_order_then_raises():
    ok = RecordingClient(FakeLiveClient())
    ok.create(system="s", messages=[], tools=[])
    replay = ReplayClient(ok.calls + [{"request": {}, "error": "TimeoutError: slow"}], "m")
    assert replay.create(system="s", messages=[], tools=[]).usage.input_tokens == 1200
    with pytest.raises(RuntimeError, match="recorded failure: TimeoutError: slow"):
        replay.create(system="s", messages=[], tools=[])
    with pytest.raises(RuntimeError, match="no recorded response left"):
        replay.create(system="s", messages=[], tools=[])


# ------------------------------------------------------------------------- runs


def test_mock_run_saves_everything_and_grades_after_generation(tmp_path, dataset, stubbed, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-recorded")
    report, path = run(tmp_path, dataset)
    assert path.parent == tmp_path / "out" and path.name.endswith("_mock_rag_eval.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(report))
    assert (saved["format"], saved["git_commit"], saved["api_calls"], saved["stopped"]) == (4, "abc1234", 0, "")
    assert saved["manifest"]["report"] == {"kind": "rag_eval", "schema_version": 4}
    assert saved["usage"]["incurred_est_cost_usd"] == 0.0 and saved["usage"]["logical_invocations"] == len(
        [c for q in saved["questions"] for c in q["model_calls"]]
    )
    assert saved["config"]["reranker"] == "fake-reranker" and saved["config"]["top_k"] == 5
    assert len(saved["prompt_sha256"]) == len(saved["dataset_sha256"]) == 64
    first = saved["questions"][0]
    assert first["result"]["citation_state"] == "verified" and first["model_calls"][0]["response"]["model"] == (
        "extractive-mock"
    )
    requests = json.dumps([q["model_calls"] for q in saved["questions"]])
    assert "SECRET-REFERENCE" not in requests and "expected_sources" not in requests  # references never sent
    assert "sk-ant" not in path.read_text(encoding="utf-8")  # nor credentials
    summary = saved["grading"]["summary"]
    assert (summary["questions"], summary["required_sources_retrieved"], summary["answer_correctness"]) == (
        2,
        1,
        "manual review required",
    )
    # q-none has no required source: excluded from the coverage denominator, graded as an abstention instead
    assert (
        summary["required_sources_questions"],
        summary["abstention_questions"],
        summary["correct_abstentions"],
        summary["abstained_on_answerable"],
    ) == (1, 1, 1, 0)
    assert saved["grading"]["per_question"]["q-none"]["required_sources_retrieved"] is None
    assert saved["grading"]["per_question"]["q-total"]["status_acceptable"] is True


def test_live_run_respects_the_call_and_cost_limits(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=1), FakeLiveClient)
    assert report["api_calls"] == 1 and report["stopped"] == "call limit 1 reached before q-none"
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_cost_usd=0.001), FakeLiveClient)
    assert report["questions"] == [] and report["stopped"].startswith("cost limit $0.001 would be reached by q-total")
    report, _ = run(tmp_path, dataset, RunConfig(generation="live"), FakeLiveClient)
    assert report["api_calls"] == 2 and report["total_estimated_cost_usd"] == pytest.approx(
        2 * Settings().estimate_cost(1200, 80)
    )


def test_live_run_stops_on_the_first_api_error_and_keeps_it(tmp_path, dataset, stubbed):
    report, path = run(
        tmp_path,
        dataset,
        RunConfig(generation="live"),
        lambda: FakeLiveClient(error=PermissionError("billing disabled")),
    )
    assert len(report["questions"]) == 1 and report["stopped"].startswith("API error on q-total: PermissionError")
    assert report["questions"][0]["result"]["outcome"] == "generation_failed" and path.exists()


def test_an_interrupted_run_is_still_saved(tmp_path, dataset, stubbed):
    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, dataset, factory=interrupt)
    (saved,) = (tmp_path / "out").glob("*.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["stopped"] == "interrupted: KeyboardInterrupt: "


def test_grade_handles_missing_retrieval_and_answers():
    entries = [
        {
            "id": "q",
            "model_calls": [],
            "result": {
                "retrieval": None,
                "context": None,
                "answer": None,
                "generation": None,
                "timings_ms": {},
                "citation_state": "not_applicable",
                "outcome": "retrieval_failed",
            },
        }
    ]
    g = grade(entries, {"q": {"acceptable_statuses": ["answered"], "expected_answer": "x", "expected_sources": ["D1"]}})
    assert g["per_question"]["q"] == {
        "status": None,
        "status_acceptable": False,
        "required_sources_retrieved": False,
        "required_sources_in_context": False,
        "citation_state": "not_applicable",
        "outcome": "retrieval_failed",
        "abstention_expected": False,
        "termination": None,
        "search_requests": 1,
        "unique_documents": 0,
        "unique_chunks": 0,
        "context_estimated_tokens": 0,
        "retrieval_calls": 1,
        "undelivered_chunks": 0,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "latency_ms": 0.0,
        # Checkpoint 13 additions
        "answerable": True,
        "abstention_acceptable": False,
        "required_source_recall": 0.0,
        "reciprocal_rank": 0.0,
        "citations": 0,
        "citations_verified": 0,
        "missing_required_citation": False,
        "infrastructure_error": True,
        "repeated_searches": 0,
        "executed_searches": 0,
        "searches_without_new_evidence": 0,
        "searches_with_undelivered_evidence": 0,
    }
    assert g["summary"]["no_model_answer"] == 1 and g["summary"]["mean_unique_chunks"] == 0
    assert grade([], {})["summary"]["mean_latency_ms"] == 0.0


# ---------------------------------------------------------------- replay / revalidate


def replay(report):
    return replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())


def test_replay_of_unchanged_inputs_is_exact(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    out = replay(report)
    assert out["counts"] == {"exact": 2, "diagnostic": 0, "not_reproduced": 0}
    assert out["questions"][0]["replayed_result"]["outcome"] == "answered"


def test_replay_of_a_recorded_api_failure(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset, RunConfig(generation="live"), lambda: FakeLiveClient(error=TimeoutError("t")))
    assert replay(report)["questions"][0]["status"] == "exact"  # same request, same failure outcome


def test_changed_request_makes_a_diagnostic_replay_even_with_the_same_answer(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    report["questions"][0]["model_calls"][0]["request"]["system"] = "an older prompt"
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"] == [
        "model request differs (prompt, tools, question or sources changed)"
    ]


def test_same_request_but_different_result_is_not_reproduced(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    report["questions"][0]["result"]["citations"][0]["verified"] = False
    q = replay(report)["questions"][0]
    assert q["status"] == "not_reproduced" and q["differences"] == ["result differs: citations"]


def test_model_call_count_mismatches_are_diagnostic(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    report["questions"][0]["model_calls"] = []  # pretend the recording made no call
    assert replay(report)["questions"][0]["differences"][0] == (
        "the recorded run made no model call, the replay needed one"
    )
    report, _ = run(tmp_path, dataset)
    stubbed.hits = []  # now retrieval finds nothing: the pipeline abstains without a call
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"][0] == (
        "the replay made no model call (retrieval or context differ)"
    )


def test_pipeline_abstention_without_a_call_replays_exactly(tmp_path, dataset, stubbed):
    stubbed.hits = []
    report, _ = run(tmp_path, dataset)
    assert report["questions"][0]["model_calls"] == [] and replay(report)["counts"]["exact"] == 2


def test_revalidation_reports_changed_verdicts_only(tmp_path, dataset, stubbed):
    stubbed.hits = [ranked("D001", 0, len(INVOICE), 1)]
    report, _ = run(tmp_path, dataset)
    out = revalidate_report(report, SCENARIOS)
    assert out["changed"] == [] and out["revalidated"] == 2
    assert out["questions"][1]["verified_now"] == []  # the abstention had nothing to check
    changed = SimpleNamespace(name="s1", documents=[SimpleNamespace(doc_id="D001", text=INVOICE.replace("800", "900"))])
    assert revalidate_report(report, {"s1": changed})["changed"] == ["q-total"]
    report["questions"][0]["result"]["decided_by"] = "pipeline"
    assert revalidate_report(report, SCENARIOS)["questions"][0]["note"] == "no model answer to check"


# ----------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    calls = SimpleNamespace(indexed=[], runs=[], replays=[], live_clients=[], counts=None, changed=[], provenance=None)
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: Settings(rag_timeout_s=30.0)))
    monkeypatch.setattr(cli, "connect_memory", lambda: "memory")
    monkeypatch.setattr(cli, "load_embedder", lambda: EMBEDDER)
    monkeypatch.setattr(cli, "load_reranker", lambda: RERANKER)
    monkeypatch.setattr(cli, "load_scenario", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(cli, "index_scenario", lambda c, e, s, payload_index: calls.indexed.append(s.name))
    monkeypatch.setattr(
        cli, "load_questions", lambda path: [Question("a", "s1", "x", "q?"), Question("b", "s2", "x", "?")]
    )
    monkeypatch.setattr(
        cli,
        "LiveClient",
        lambda s, timeout_s, max_retries: calls.live_clients.append((timeout_s, max_retries)) or "LIVE",
    )

    def fake_run(
        client, embedder, reranker, scenarios, questions, config, settings, make_client, dataset, out_dir, **kw
    ):
        calls.runs.append((reranker, sorted(scenarios), [q.id for q in questions], config, make_client(), out_dir))
        summary = {
            "questions": len(questions),
            "status_acceptable": 1,
            "required_sources_retrieved": 1,
            "required_sources_in_context": 1,
            "citations_all_verified": 1,
            "citation_free_abstentions": 0,
            "citations_failed": 0,
            "answer_correctness": "manual review required",
        }
        return {
            "questions": questions,
            "api_calls": 0,
            "total_estimated_cost_usd": 0.0,
            "stopped": "",
            "grading": {"summary": summary},
        }, tmp_path / "r.json"

    def fake_replay(report, client, embedder, reranker, scenarios, settings):
        calls.replays.append((reranker, sorted(scenarios)))
        return {
            "replayed": 2,
            "counts": calls.counts or {"exact": 2, "diagnostic": 0, "not_reproduced": 0},
            "questions": [
                {"id": "a", "status": "exact", "differences": []},
                {"id": "b", "status": "diagnostic", "differences": ["model request differs"]},
            ],
            "provenance": calls.provenance
            or {"status": "partially_verifiable", "unverifiable": ["scenarios"], "differences": []},
            "usage": {"input_tokens": 1200, "output_tokens": 80, "est_cost_usd": 0.00016},
        }

    monkeypatch.setattr(cli, "run_evaluation", fake_run)
    monkeypatch.setattr(cli, "replay_report", fake_replay)
    monkeypatch.setattr(
        cli, "revalidate_report", lambda report, scenarios: {"revalidated": 2, "changed": calls.changed}
    )
    report = tmp_path / "saved.json"
    report.write_text(
        json.dumps({"config": {"rerank": "fake-reranker"}, "questions": [{"scenario": "s1"}, {"scenario": "s2"}]}),
        encoding="utf-8",
    )
    calls.report = report
    return calls


def test_cli_live_needs_explicit_authorization(cli_env, capsys):
    assert cli.main(["run", "--live"]) == 2
    assert "--authorize-live-api-calls" in capsys.readouterr().err and cli_env.runs == []


def test_cli_mock_run_by_default(cli_env, capsys):
    assert cli.main(["run", "--top-k", "3", "--candidates", "8", "--budget", "1000", "--ids", "a"]) == 0
    reranker, scenarios, ids, config, client, out_dir = cli_env.runs[0]
    assert (reranker, scenarios, ids) == (RERANKER, ["s1"], ["a"]) and isinstance(client, ExtractiveMockClient)
    assert (config.generation, config.top_k, config.candidates, config.context_budget) == ("mock", 3, 8, 1000)
    assert out_dir == evaluation.default_out_dir() and cli_env.indexed == ["s1"]
    out = capsys.readouterr().out
    assert "1 question(s), 0 API call(s)" in out and "answer correctness: manual review required" in out


def test_cli_authorized_live_run_uses_rag_timeout_and_no_retries(cli_env, capsys, tmp_path):
    assert (
        cli.main(
            [
                "run",
                "--live",
                "--authorize-live-api-calls",
                "--no-rerank",
                "--max-calls",
                "4",
                "--out-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    reranker, _, ids, config, client, out_dir = cli_env.runs[0]
    assert (reranker, ids, client, out_dir) == (None, ["a", "b"], "LIVE", tmp_path)
    assert (config.generation, config.rerank, config.max_calls) == ("live", False, 4)
    assert cli_env.live_clients == [(30.0, 0)]


def test_cli_reports_a_stopped_run(cli_env, capsys, monkeypatch):
    original = cli.run_evaluation

    def stopped(*args, **kw):
        report, path = original(*args)
        return report | {"stopped": "cost limit"}, path

    monkeypatch.setattr(cli, "run_evaluation", stopped)
    cli.main(["run"])
    assert "| stopped: cost limit" in capsys.readouterr().out


def test_cli_replay(cli_env, capsys):
    cli_env.counts = {"exact": 1, "diagnostic": 1, "not_reproduced": 0}
    assert cli.main(["replay", str(cli_env.report), "--save"]) == 1  # one diagnostic replay
    out = capsys.readouterr().out
    assert "a: exact\n" in out and "b: diagnostic (model request differs)" in out
    assert cli_env.replays == [(RERANKER, ["s1", "s2"])]
    assert (cli_env.report.parent / "saved.replay.json").exists()
    cli_env.counts = {"exact": 2, "diagnostic": 0, "not_reproduced": 0}
    assert cli.main(["replay", str(cli_env.report)]) == 0


def test_cli_replay_without_reranker(cli_env, tmp_path):
    report = tmp_path / "no_rerank.json"
    report.write_text(json.dumps({"config": {"rerank": False}, "questions": [{"scenario": "s1"}]}), encoding="utf-8")
    cli.main(["replay", str(report)])
    assert cli_env.replays[-1][0] is None


def test_cli_revalidate(cli_env, capsys):
    assert cli.main(["revalidate", str(cli_env.report)]) == 0
    assert "verdicts changed: none" in capsys.readouterr().out
    cli_env.changed = ["a"]
    assert cli.main(["revalidate", str(cli_env.report)]) == 1


# ------------------------------------------------------------------ agentic pipeline


AGENTIC = RunConfig(pipeline="agentic")


def test_agentic_run_shares_the_report_format_and_records_every_call(tmp_path, dataset, stubbed):
    report, path = run(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert report["config"]["pipeline"] == "agentic" and report["config"]["max_searches"] == 5
    assert report["prompt_sha256"] == evaluation.sha256(agentic.AGENT_SYSTEM_PROMPT)
    first = report["questions"][0]
    assert len(first["model_calls"]) == 3 and first["result"]["termination"] == "submitted"
    assert [s["status"] for s in first["result"]["searches"]] == ["retrieved", "retrieved"]
    g = report["grading"]["per_question"]["q-total"]
    assert (g["llm_calls"], g["retrieval_calls"], g["unique_chunks"], g["unique_documents"]) == (3, 2, 2, 2)
    assert g["context_estimated_tokens"] > 0 and report["grading"]["summary"]["llm_calls"] == 6
    assert "SECRET-REFERENCE" not in json.dumps([q["model_calls"] for q in report["questions"]])


def test_agentic_replay_compares_every_call(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert replay(report)["counts"]["exact"] == 2
    report["questions"][0]["model_calls"] = report["questions"][0]["model_calls"][:2]  # one recorded call fewer
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"][0] == (
        "number of model calls differs (recorded 2, replayed 3)"
    )
    report, _ = run(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    report["questions"][1]["model_calls"][1]["request"]["messages"][0]["content"] = "an edited question"
    assert replay(report)["questions"][1]["differences"][0] == (
        "model request differs (prompt, tools, question or sources changed)"
    )


def test_live_agentic_run_reserves_the_per_question_call_limit(tmp_path, dataset, stubbed):
    config = RunConfig(pipeline="agentic", generation="live", max_calls=6, max_cost_usd=1.0)
    report, _ = run(tmp_path, dataset, config, factory=agentic.AgenticMockClient)
    assert report["api_calls"] == 3 and report["stopped"] == "call limit 6 reached before q-none"
    tight = RunConfig(pipeline="agentic", generation="live", max_cost_usd=0.005)
    report, _ = run(tmp_path, dataset, tight, factory=agentic.AgenticMockClient)
    assert report["questions"] == [] and report["stopped"].startswith("cost limit")


def test_comparison_runs_both_pipelines_at_normal_and_restricted_top_k(tmp_path, dataset, stubbed):
    summary, path = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(),
        Settings(),
        lambda p: agentic.AgenticMockClient() if p == "agentic" else ExtractiveMockClient(),
        dataset,
        tmp_path / "out",
    )
    assert [(r["setting"], r["top_k"], r["pipeline"]) for r in summary["runs"]] == [
        ("normal", 5, "standard"),
        ("normal", 5, "agentic"),
        ("restricted", 1, "standard"),
        ("restricted", 1, "agentic"),
    ]
    assert path.name.endswith("_mock_rag_compare.json") and len(list((tmp_path / "out").glob("*.json"))) == 5
    assert all(
        Path_(r["report"]).name.split("_", 1)[1].startswith(f"{r['setting']}_{r['pipeline']}_mock")
        for r in summary["runs"]
    )
    assert "pipeline" not in summary["shared"] and "not general superiority" in summary["note"]
    assert [r["summary"]["llm_calls"] for r in summary["runs"]] == [2, 6, 2, 6]


def test_comparison_shares_one_call_limit_across_runs(tmp_path, dataset, stubbed):
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(generation="live", max_calls=8, max_cost_usd=1.0),
        Settings(),
        lambda p: agentic.AgenticMockClient() if p == "agentic" else FakeLiveClient(),
        dataset,
        tmp_path / "out",
    )
    assert [r["questions"] for r in summary["runs"]] == [2, 1, 2, 0]
    assert summary["runs"][3]["stopped"] == "call limit 1 reached before q-total"


def test_cli_agentic_run_and_limits(cli_env):
    assert (
        cli.main(
            ["run", "--pipeline", "agentic", "--max-llm-calls", "4", "--max-searches", "2", "--token-budget", "9000"]
        )
        == 0
    )
    config, client = cli_env.runs[0][3], cli_env.runs[0][4]
    assert (config.pipeline, config.max_llm_calls, config.max_searches, config.token_budget) == ("agentic", 4, 2, 9000)
    assert isinstance(client, agentic.AgenticMockClient)


def test_cli_compare(cli_env, capsys, monkeypatch, tmp_path):
    seen = []

    def fake_compare(
        client, embedder, reranker, scenarios, questions, config, settings, make_client, dataset, out_dir, baseline
    ):
        seen.append((config, make_client("agentic"), make_client("standard"), baseline))
        s = {
            "questions": 2,
            "status_acceptable": 2,
            "required_sources_retrieved": 2,
            "required_sources_in_context": 2,
            "citations_all_verified": 1,
            "citation_free_abstentions": 1,
            "citations_failed": 0,
            "answer_correctness": "manual review required",
            "llm_calls": 6,
            "retrieval_calls": 4,
            "mean_unique_chunks": 2.0,
            "cost_usd": 0.0,
        }
        return {
            "runs": [
                {"setting": "normal", "top_k": 5, "pipeline": "agentic", "questions": 2, "stopped": "", "summary": s},
                {
                    "setting": "restricted",
                    "top_k": 1,
                    "pipeline": "agentic",
                    "questions": 0,
                    "stopped": "call limit",
                    "summary": s,
                },
            ]
        }, tmp_path / "c.json"

    monkeypatch.setattr(cli, "run_comparison", fake_compare)
    assert cli.main(["compare"]) == 0
    config, agentic_client, standard_client, baseline = seen[0]
    assert baseline is None
    assert config.top_k == 5 and config.pipeline == "standard" and config.generation == "mock"
    assert isinstance(agentic_client, agentic.AgenticMockClient) and isinstance(standard_client, ExtractiveMockClient)
    out = capsys.readouterr().out
    assert "normal     top-k 5 agentic  | 2 question(s), 6 LLM call(s), 4 retrieval(s)" in out
    assert "| stopped: call limit" in out and "comparison: " in out
    assert cli.main(["compare", "--live"]) == 2  # still needs explicit authorization


def test_answerable_question_abstentions_are_counted_separately():
    entries = [
        {
            "id": "q",
            "model_calls": [{}],
            "result": {
                "retrieval": None,
                "context": None,
                "answer": {"status": "insufficient_evidence"},
                "generation": None,
                "timings_ms": {},
                "citation_state": "no_citations",
                "outcome": "insufficient_evidence",
                "termination": "submitted",
                "searches": [{"status": "repeated"}, {"status": "retrieved"}],
            },
        }
    ]
    g = grade(entries, {"q": {"acceptable_statuses": ["answered"], "expected_answer": "x", "expected_sources": ["D1"]}})
    s = g["summary"]
    assert (s["abstained_on_answerable"], s["terminations"], s["search_requests"], s["retrieval_calls"]) == (
        1,
        {"submitted": 1},
        2,
        1,
    )


# ------------------------------------------------------- global stop and baseline reuse


def test_an_api_error_stops_the_whole_comparison(tmp_path, dataset, stubbed):
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(generation="live"),
        Settings(),
        lambda p: FakeLiveClient(error=PermissionError("billing disabled")),
        dataset,
        tmp_path / "out",
    )
    first, *rest = summary["runs"]
    assert first["stopped"].startswith("API error on q-total: PermissionError") and first["questions"] == 1
    assert summary["stopped"].startswith("comparison stopped after a failure in normal/standard: API error on q-total")
    assert [r["not_run"] for r in rest] == [summary["stopped"]] * 3 and len(list((tmp_path / "out").glob("*"))) == 2


def baseline_report(tmp_path, dataset):
    report, path = run(tmp_path, dataset, RunConfig(generation="live"), FakeLiveClient)
    return report, path


def test_a_recorded_standard_report_stands_in_for_the_normal_standard_run(tmp_path, dataset, stubbed):
    _, path = baseline_report(tmp_path, dataset)
    made = []
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(generation="live"),
        Settings(),
        lambda p: made.append(p) or FakeLiveClient(),
        dataset,
        tmp_path / "cmp",
        baseline=path,
    )
    first = summary["runs"][0]
    assert first["report"] == str(path) and first["recorded_baseline"] and first["summary"]["llm_calls"] == 2
    assert "standard" in made and made.count("standard") == 2  # only the restricted standard run asked again
    assert summary["baseline"] == str(path) and summary["stopped"] == ""


def test_incompatible_baselines_are_refused(tmp_path, dataset, stubbed):
    report, _ = baseline_report(tmp_path, dataset)
    questions, config, settings = load_questions(dataset), RunConfig(generation="live"), Settings()
    assert evaluation.baseline_problems(report, config, settings, questions) == []
    old = json.loads(json.dumps(report))
    del old["config"]["rrf_k"]  # pre-8.2 reports did not record it (the default applied)
    assert evaluation.baseline_problems(old, config, settings, questions) == []
    bad = json.loads(json.dumps(report))
    bad["config"] |= {"top_k": 3, "rerank": False, "pipeline": "agentic"}
    bad["settings"]["model"] = "another-model"
    bad["questions"][0]["model_calls"][0]["request"]["system"] = "older prompt"
    bad["questions"][1]["result"]["generation"]["mode"] = "mock"
    bad["stopped"] = "cost limit"
    problems = evaluation.baseline_problems(bad, config, settings, questions[::-1])
    assert problems == [
        "config top_k: recorded 3, expected 5",
        "config rerank differs",
        "setting model: recorded 'another-model', now 'claude-haiku-5-5'",
        "not a Standard RAG report",
        "question set differs",
        "q-total: recorded prompt or answer tool differs from the current Standard RAG",
        "q-none: generation 'mock', expected 'live'",
        "the recorded run stopped: cost limit",
    ]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="baseline report is not compatible: config top_k"):
        evaluation.run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            SCENARIOS,
            questions,
            config,
            settings,
            lambda p: FakeLiveClient(),
            dataset,
            tmp_path,
            baseline=path,
        )


def test_cli_compare_with_a_recorded_baseline_and_a_global_stop(cli_env, capsys, monkeypatch, tmp_path):
    s = {
        "questions": 2,
        "status_acceptable": 2,
        "required_sources_questions": 1,
        "required_sources_retrieved": 1,
        "required_sources_in_context": 1,
        "citations_all_verified": 2,
        "citation_free_abstentions": 0,
        "citations_failed": 0,
        "answer_correctness": "manual review required",
        "llm_calls": 2,
        "retrieval_calls": 2,
        "mean_unique_chunks": 2.0,
        "cost_usd": 0.001,
    }
    runs = [
        {
            "setting": "normal",
            "top_k": 5,
            "pipeline": "standard",
            "questions": 2,
            "stopped": "",
            "recorded_baseline": "2026-12-01T20-26-27",
            "summary": s,
        },
        {
            "setting": "normal",
            "top_k": 5,
            "pipeline": "agentic",
            "questions": 1,
            "summary": s,
            "stopped": "API error on a: PermissionError",
        },
        {"setting": "restricted", "top_k": 1, "pipeline": "standard", "not_run": "comparison stopped"},
    ]
    monkeypatch.setattr(cli, "run_comparison", lambda *a, baseline: ({"runs": runs, "stopped": "x"}, tmp_path / "c"))
    assert cli.main(["compare", "--baseline", "b.json"]) == 1
    out = capsys.readouterr().out
    assert "2 question(s) (recorded baseline 2026-12-01T20-26-27)" in out and "sources retrieved 1/1" in out
    assert "restricted top-k 1 standard | not run: comparison stopped" in out

    def refuse(*a, baseline):
        raise ValueError("baseline report is not compatible: question set differs")

    monkeypatch.setattr(cli, "run_comparison", refuse)
    assert cli.main(["compare", "--baseline", "b.json"]) == 2
    assert "question set differs" in capsys.readouterr().err


def test_cli_live_runs_never_retry(cli_env, monkeypatch):
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: Settings(rag_max_retries=3)))
    cli.main(["run", "--live", "--authorize-live-api-calls"])
    assert cli_env.live_clients == [(60.0, 0)]  # RAG_MAX_RETRIES from .env does not apply to evaluation


@pytest.mark.parametrize(
    "decided_by, problems, citations, state",
    [
        ("pipeline", [], [], "not_applicable"),
        ("model", ["bad quote"], [{}], "failed"),
        ("model", [], [{}], "verified"),
        ("model", [], [], "no_citations"),
    ],
)
def test_citation_state_is_derived_for_reports_saved_before_the_field_existed(decided_by, problems, citations, state):
    old = {"decided_by": decided_by, "citation_problems": problems, "citations": citations}
    assert evaluation.citation_state(old) == state
    assert evaluation.citation_state(old | {"citation_state": "verified"}) == "verified"


# ------------------------------------------------------------------ LangGraph pipeline and parity


LANGGRAPH = RunConfig(pipeline="langgraph")


def test_langgraph_runs_share_the_report_format_and_replay_exactly(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset, LANGGRAPH, factory=agentic.AgenticMockClient)
    assert report["config"]["pipeline"] == "langgraph" and report["prompt_sha256"] == evaluation.sha256(
        agentic.AGENT_SYSTEM_PROMPT
    )
    first = report["questions"][0]
    assert first["result"]["pipeline"] == "langgraph" and first["result"]["events"][-1]["node"] == "finalize"
    assert len(first["model_calls"]) == 3 and report["grading"]["per_question"]["q-total"]["retrieval_calls"] == 2
    assert replay(report)["counts"]["exact"] == 2


def test_multi_agent_runs_share_the_report_format_budgets_and_exact_replay(tmp_path, dataset, stubbed):
    from ledger_wizard.rag.multi_agent import (
        REVIEW_TOOL,
        REVIEWER_SYSTEM_PROMPT,
        MultiAgentMockClient,
        revision_instruction,
    )

    config = RunConfig(
        pipeline="multi_agent", max_llm_calls=10, max_searches=6, token_budget=40_000, context_budget=4000
    )
    report, _ = run(tmp_path, dataset, config, factory=MultiAgentMockClient)
    both = 2 * chr(10)  # the researcher and reviewer prompts and the revision instruction (14.1, F3)
    assert report["prompt_sha256"] == evaluation.sha256(
        agentic.AGENT_SYSTEM_PROMPT + both + REVIEWER_SYSTEM_PROMPT + both + revision_instruction()
    )
    assert report["tool_sha256"] == evaluation.sha256(json.dumps([*agentic.TOOLS, REVIEW_TOOL], sort_keys=True))
    assert report["manifest"]["recorded"]["agent"] == {"max_llm_calls": 10, "max_searches": 6, "token_budget": 40_000}
    first = report["questions"][0]
    assert first["result"]["pipeline"] == "multi_agent" and first["result"]["limits"]["max_model_calls"] == 10
    assert [c["request"]["system"] == REVIEWER_SYSTEM_PROMPT for c in first["model_calls"]] == [False] * 3 + [True]
    assert first["result"]["termination"] == "accepted" and first["result"]["llm_calls"] == 4
    assert replay(report)["counts"]["exact"] == 2  # both roles replay from the one recorded transport
    assert evaluation.recorded_manifest({k: v for k, v in report.items() if k != "manifest"})["recorded"]["agent"] == {
        "max_llm_calls": 10,
        "max_searches": 6,
        "token_budget": 40_000,
    }


@pytest.mark.parametrize("change", ["review", "candidate", "handoff", "published", "route", "usage", "limits"])
def test_multi_agent_replay_detects_a_changed_workflow_record(tmp_path, dataset, stubbed, change):
    """14.1 (F1): replay compares the whole workflow record, not only the final answer; timing is excluded."""
    from ledger_wizard.rag.multi_agent import MultiAgentMockClient

    report, _ = run(
        tmp_path, dataset, RunConfig(pipeline="multi_agent", max_llm_calls=10), factory=MultiAgentMockClient
    )
    recorded = json.loads(json.dumps(report))
    res = recorded["questions"][0]["result"]
    res["usage_by_role"]["total"]["latency_ms"] = 123456.0  # timing: never a difference
    res["timings_ms"]["total"] = 999999.0
    assert replay(json.loads(json.dumps(recorded)))["counts"]["exact"] == 2
    edit = {
        "review": lambda r: r["reviews"][0].update(decision="hold"),
        "candidate": lambda r: r["candidates"][0].update(citation_state="failed"),
        "handoff": lambda r: r["handoffs"].pop(),
        "published": lambda r: r.update(published=False),
        "route": lambda r: r["route"].append("prepare_revision"),
        "usage": lambda r: r["usage_by_role"]["reviewer"].update(output_tokens=1),
        "limits": lambda r: r["limits"].update(max_revisions=2),
    }
    edit[change](res)
    q = replay(recorded)["questions"][0]
    assert (q["status"], q["differences"]) == ("not_reproduced", ["result differs: workflow"])


def test_other_pipelines_keep_their_replay_verdicts():
    plain = {
        "outcome": "answered",
        "decided_by": "model",
        "answer": None,
        "citations": [],
        "citation_problems": [],
        "pipeline": "langgraph",
        "citation_state": "no_citations",
    }
    assert "workflow" not in evaluation._verdicts(plain)


def test_normalize_request_removes_only_langchain_serialization_differences():
    request = {
        "system": "s",
        "tools": [1],
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "plain text"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "caller": {"type": "direct"}}]},
        ],
    }
    assert evaluation.normalize_request(request) == {
        "system": "s",
        "tools": [1],
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "text", "text": "plain text"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t"}]},
        ],
    }


@pytest.mark.parametrize(
    "block",
    [
        {"type": "tool_use", "id": "t", "caller": {"type": "code_execution_20250825"}},  # unexpected caller value
        {"type": "tool_use", "id": "t", "caller": {"type": "direct", "tool_id": "x"}},  # extra field inside it
        {"type": "text", "text": "x", "caller": {"type": "direct"}},  # caller on a block that is not tool use
        {"type": "tool_use", "id": "t", "caller": {"type": "direct"}, "extra": 1},  # another unexpected field
    ],
)
def test_unexpected_caller_values_and_fields_stay_visible(block):
    normalized = evaluation.normalize_request(
        {"system": "s", "tools": [], "messages": [{"role": "assistant", "content": [block]}]}
    )["messages"][0]["content"][0]
    assert normalized != {k: v for k, v in block.items() if k not in ("caller", "extra")}
    assert ("caller" in normalized) == (block.get("caller") != {"type": "direct"} or block["type"] != "tool_use")


def parity(report):
    return evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())


def test_parity_separates_behaviour_from_request_reproduction(tmp_path, dataset, stubbed):
    native, _ = run(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    out = parity(json.loads(json.dumps(native)))
    assert out["counts"] == {
        "behavioural_parity": 2,
        "requests_structurally_identical": 2,
        "requests_equal_after_documented_normalization": 0,
        "requests_different": 0,
    }
    q = out["questions"][0]
    assert (q["tools_identical"], q["system_identical"], q["model_calls"]) == (True, True, [3, 3])
    assert q["events"][:3] == ["check_limits", "call_model", "run_searches"]
    echoed = json.loads(json.dumps(native))  # as if the native requests lacked LangChain's echoed `caller` field
    for call in echoed["questions"][0]["model_calls"]:
        for m in call["request"]["messages"]:
            if m["role"] == "assistant":
                m["content"][0]["caller"] = {"type": "direct"}
    assert parity(echoed)["questions"][0]["requests"] == "equal_after_documented_normalization"
    changed = json.loads(json.dumps(native))
    changed["questions"][0]["model_calls"][0]["request"]["system"] = "another prompt"
    changed["questions"][1]["result"]["answer"]["answer"] = "something else"
    first, second = parity(changed)["questions"]
    assert (first["requests"], first["system_identical"]) == ("different", False)
    assert (second["behaviour"], second["behaviour_differences"]) == ("different", ["answer"])


def test_parity_needs_a_native_agentic_report(tmp_path, dataset, stubbed):
    standard, _ = run(tmp_path, dataset)
    with pytest.raises(ValueError, match="native Agentic RAG report"):
        parity(standard)
    none, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic", max_llm_calls=0), factory=agentic.AgenticMockClient)
    q = parity(none)["questions"][0]  # no model call on either side
    assert (q["model_calls"], q["tools_identical"], q["behaviour"]) == ([0, 0], True, "parity")


def test_cli_parity(cli_env, capsys, monkeypatch):
    out = {
        "compared": 2,
        "counts": {
            "behavioural_parity": 2,
            "requests_structurally_identical": 0,
            "requests_equal_after_documented_normalization": 2,
            "requests_different": 0,
        },
        "questions": [
            {
                "id": "a",
                "behaviour": "parity",
                "behaviour_differences": [],
                "requests": "equal_after_documented_normalization",
            },
            {"id": "b", "behaviour": "different", "behaviour_differences": ["answer"], "requests": "different"},
        ],
    }
    seen = []
    monkeypatch.setattr(
        cli, "parity_report", lambda report, client, emb, reranker, scenarios, settings: seen.append(reranker) or out
    )
    assert cli.main(["parity", str(cli_env.report), "--save"]) == 0
    text = capsys.readouterr().out
    assert "a: behaviour parity, requests equal_after_documented_normalization" in text
    assert (
        "behavioural parity 2/2 | request payloads structurally identical 0, equal after documented normalization 2"
        in text
        and "b: behaviour different" in text
    )
    assert seen == [RERANKER] and len(list(cli_env.report.parent.glob("saved.langgraph-parity-*.json"))) == 1
    out["counts"]["behavioural_parity"] = 1
    assert cli.main(["parity", str(cli_env.report)]) == 1

    def refuse(*a):
        raise ValueError("parity needs a native Agentic RAG report")

    monkeypatch.setattr(cli, "parity_report", refuse)
    assert cli.main(["parity", str(cli_env.report)]) == 2
    assert "native Agentic RAG report" in capsys.readouterr().err


def test_cli_langgraph_runs_use_the_offline_stand_in(cli_env):
    cli.main(["run", "--pipeline", "langgraph"])
    assert cli_env.runs[0][3].pipeline == "langgraph" and isinstance(cli_env.runs[0][4], agentic.AgenticMockClient)


def test_cli_multi_agent_runs_use_the_offline_stand_ins(cli_env):
    from ledger_wizard.rag.multi_agent import MultiAgentMockClient

    cli.main(["run", "--pipeline", "multi_agent", "--max-llm-calls", "10"])
    assert cli_env.runs[0][3].pipeline == "multi_agent" and isinstance(cli_env.runs[0][4], MultiAgentMockClient)


# --------------------------------------------- model-integration failures stop the run (review F3)


def test_a_request_construction_failure_stops_a_langgraph_run(tmp_path, dataset, stubbed, monkeypatch):
    from ledger_wizard.rag import langchain_model

    monkeypatch.setattr(langchain_model, "inference_options", lambda settings: {"max_tokens": -1})  # never matches
    report, path = run(
        tmp_path, dataset, RunConfig(pipeline="langgraph", generation="live", max_cost_usd=1.0), factory=FakeLiveClient
    )
    assert len(report["questions"]) == 1 and report["questions"][0]["model_calls"] == []  # failed before the recorder
    assert (
        report["stopped"].startswith(
            "model integration error on q-total: generation failed: ValueError: request options changed"
        )
        and path.exists()
    )


def test_a_response_conversion_failure_keeps_the_recorded_response_and_its_cost(
    tmp_path, dataset, stubbed, monkeypatch
):
    from ledger_wizard.rag.langchain_model import ProjectChatAnthropic

    def broken(self, data, **kwargs):
        raise TypeError("unexpected response shape")

    monkeypatch.setattr(ProjectChatAnthropic, "_format_output", broken)
    report, _ = run(
        tmp_path, dataset, RunConfig(pipeline="langgraph", generation="live", max_cost_usd=1.0), factory=FakeLiveClient
    )
    (q,) = report["questions"]
    assert "response" in q["model_calls"][0] and "error" not in q["model_calls"][0]  # the API call itself succeeded
    assert report["stopped"] == (
        "model integration error on q-total: generation failed: TypeError: unexpected response shape"
    )
    assert report["api_calls"] == 1 and report["total_estimated_cost_usd"] == pytest.approx(
        Settings().estimate_cost(1200, 80)
    )  # usage of the recorded response, not lost with the conversion


# ------------------------------------------ infrastructure failures stop everything (review 10.3 F5)


def test_retrieval_infrastructure_failures_are_told_apart_from_normal_outcomes():
    def res(outcome, error=""):
        return {"outcome": outcome, "error": error}

    assert evaluation.infrastructure_failure(res("retrieval_failed", "retrieval failed: StaleIndexError: reindex"))
    assert evaluation.infrastructure_failure(res("retrieval_failed", "retrieval preflight failed: LookupError: x"))
    assert not evaluation.infrastructure_failure(  # a BM25-only question without searchable terms
        res("retrieval_failed", "retrieval failed: NoSearchableTermsError: query has no searchable terms")
    )
    assert not evaluation.infrastructure_failure(res("insufficient_evidence"))  # empty results / abstention


@pytest.mark.parametrize("config", [RunConfig(), AGENTIC, LANGGRAPH])
def test_a_retrieval_failure_stops_the_run_and_the_whole_comparison(tmp_path, dataset, stubbed, monkeypatch, config):
    def down(*a, **k):
        raise ConnectionError("qdrant unreachable")

    monkeypatch.setattr(pipeline, "retrieve", down)
    monkeypatch.setattr(agentic, "preflight", down)
    report, path = run(tmp_path, dataset, config, factory=agentic.AgenticMockClient)
    assert len(report["questions"]) == 1 and report["fatal"] is True and path.exists()  # partial report kept
    assert (
        report["stopped"].startswith("retrieval failure on q-total: retrieval")
        and "ConnectionError" in report["stopped"]
    )
    assert report["questions"][0]["model_calls"] == []  # no model call after a failed retrieval
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(),
        Settings(),
        lambda p: agentic.AgenticMockClient() if p == "agentic" else ExtractiveMockClient(),
        dataset,
        tmp_path / "c",
    )
    assert [r.get("not_run", "") != "" for r in summary["runs"]] == [False, True, True, True]
    assert "retrieval failure on q-total" in summary["stopped"]


def test_empty_results_do_not_stop_a_run(tmp_path, dataset, stubbed):
    stubbed.hits = []
    report, _ = run(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert report["stopped"] == "" and "fatal" not in report and len(report["questions"]) == 2


def test_a_model_integration_failure_stops_the_whole_comparison(tmp_path, dataset, stubbed, monkeypatch):
    from ledger_wizard.rag import langchain_model

    monkeypatch.setattr(langchain_model, "inference_options", lambda settings: {"max_tokens": -1})
    report, _ = run(tmp_path, dataset, LANGGRAPH, factory=agentic.AgenticMockClient)
    assert report["fatal"] and report["stopped"].startswith("model integration error on q-total")
    monkeypatch.setattr(evaluation, "COMPARISON", {"normal": 5})  # one setting: standard, then agentic
    monkeypatch.setattr(
        evaluation,
        "run_evaluation",
        lambda *a, **k: (
            (dict(report, questions=[]), tmp_path / "r.json")
            if k["label"].endswith("standard")
            else pytest.fail("ran on")
        ),
    )
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        load_questions(dataset),
        RunConfig(),
        Settings(),
        lambda p: None,
        dataset,
        tmp_path / "c",
    )
    assert summary["runs"][1]["not_run"].startswith(
        "comparison stopped after a failure in normal/standard: model integration error"
    )
