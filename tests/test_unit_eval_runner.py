"""Unit tests: the RAG evaluation runner (run, grade, limits, failure records, durable reports, comparisons and baselines, transport and retrieval backends) and its CLI. Scripted clients and stubbed retrieval; no API."""

import contextlib
import copy
import json
from pathlib import Path
from pathlib import Path as Path_
from types import SimpleNamespace

import pytest
from eval_support import (
    AGENTIC,
    EMBEDDER,
    EVAL_SCENARIOS,
    LANGGRAPH,
    RERANKER,
    FakeLiveClient,
    History,
    NoRetries,
    Unconvertible,
    run_eval,
)
from rag_support import message, tool

from ledger_wizard import telemetry
from ledger_wizard.agent import llm
from ledger_wizard.config import Settings
from ledger_wizard.provenance import sha256_text
from ledger_wizard.rag import agentic, cli, evaluation, pipeline
from ledger_wizard.rag.evals import dataset as ds
from ledger_wizard.rag.evals.usage import recorded_transport, transport_attempts
from ledger_wizard.rag.evaluation import (
    ClientConfigurationError,
    InvocationBudget,
    InvocationLimitExceeded,
    PersistenceError,
    Question,
    RecordingClient,
    RunConfig,
    grade,
    load_questions,
    load_references,
    new_report_path,
    run_comparison,
    run_evaluation,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.search import RetrievalResult

pytestmark = pytest.mark.unit


def baseline_report(tmp_path, dataset):
    report, path = run_eval(tmp_path, dataset, RunConfig(generation="live"), FakeLiveClient)
    return report, path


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


def test_mock_run_saves_everything_and_grades_after_generation(tmp_path, dataset, stubbed, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-recorded")
    report, path = run_eval(tmp_path, dataset)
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
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=1), FakeLiveClient)
    assert report["api_calls"] == 1 and report["stopped"] == "call limit 1 reached before q-none"
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_cost_usd=0.001), FakeLiveClient)
    assert report["questions"] == [] and report["stopped"].startswith("cost limit $0.001 would be reached by q-total")
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live"), FakeLiveClient)
    assert report["api_calls"] == 2 and report["total_estimated_cost_usd"] == pytest.approx(
        2 * Settings().estimate_cost(1200, 80)
    )


def test_live_run_stops_on_the_first_api_error_and_keeps_it(tmp_path, dataset, stubbed):
    report, path = run_eval(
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
        run_eval(tmp_path, dataset, factory=interrupt)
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
        # answer-quality fields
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


def test_agentic_run_shares_the_report_format_and_records_every_call(tmp_path, dataset, stubbed):
    report, path = run_eval(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert report["config"]["pipeline"] == "agentic" and report["config"]["max_searches"] == 5
    assert report["prompt_sha256"] == sha256_text(agentic.AGENT_SYSTEM_PROMPT)
    first = report["questions"][0]
    assert len(first["model_calls"]) == 3 and first["result"]["termination"] == "submitted"
    assert [s["status"] for s in first["result"]["searches"]] == ["retrieved", "retrieved"]
    g = report["grading"]["per_question"]["q-total"]
    assert (g["llm_calls"], g["retrieval_calls"], g["unique_chunks"], g["unique_documents"]) == (3, 2, 2, 2)
    assert g["context_estimated_tokens"] > 0 and report["grading"]["summary"]["llm_calls"] == 6
    assert "SECRET-REFERENCE" not in json.dumps([q["model_calls"] for q in report["questions"]])


def test_live_agentic_run_reserves_the_per_question_call_limit(tmp_path, dataset, stubbed):
    config = RunConfig(pipeline="agentic", generation="live", max_calls=6, max_cost_usd=1.0)
    report, _ = run_eval(tmp_path, dataset, config, factory=agentic.AgenticMockClient)
    assert report["api_calls"] == 3 and report["stopped"] == "call limit 6 reached before q-none"
    tight = RunConfig(pipeline="agentic", generation="live", max_cost_usd=0.005)
    report, _ = run_eval(tmp_path, dataset, tight, factory=agentic.AgenticMockClient)
    assert report["questions"] == [] and report["stopped"].startswith("cost limit")


def test_comparison_runs_both_pipelines_at_normal_and_restricted_top_k(tmp_path, dataset, stubbed):
    summary, path = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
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
        EVAL_SCENARIOS,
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


def test_an_api_error_stops_the_whole_comparison(tmp_path, dataset, stubbed):
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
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


def test_a_recorded_standard_report_stands_in_for_the_normal_standard_run(tmp_path, dataset, stubbed):
    _, path = baseline_report(tmp_path, dataset)
    made = []
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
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
            EVAL_SCENARIOS,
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


def test_cli_langgraph_runs_use_the_offline_stand_in(cli_env):
    cli.main(["run", "--pipeline", "langgraph"])
    assert cli_env.runs[0][3].pipeline == "langgraph" and isinstance(cli_env.runs[0][4], agentic.AgenticMockClient)


def test_cli_multi_agent_runs_use_the_offline_stand_ins(cli_env):
    from ledger_wizard.rag.multi_agent import MultiAgentMockClient

    cli.main(["run", "--pipeline", "multi_agent", "--max-llm-calls", "10"])
    assert cli_env.runs[0][3].pipeline == "multi_agent" and isinstance(cli_env.runs[0][4], MultiAgentMockClient)


def test_a_request_construction_failure_stops_a_langgraph_run(tmp_path, dataset, stubbed, monkeypatch):
    from ledger_wizard.rag import langchain_model

    monkeypatch.setattr(langchain_model, "inference_options", lambda settings: {"max_tokens": -1})  # never matches
    report, path = run_eval(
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
    report, _ = run_eval(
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
    report, path = run_eval(tmp_path, dataset, config, factory=agentic.AgenticMockClient)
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
        EVAL_SCENARIOS,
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
    report, _ = run_eval(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert report["stopped"] == "" and "fatal" not in report and len(report["questions"]) == 2


def test_a_model_integration_failure_stops_the_whole_comparison(tmp_path, dataset, stubbed, monkeypatch):
    from ledger_wizard.rag import langchain_model

    monkeypatch.setattr(langchain_model, "inference_options", lambda settings: {"max_tokens": -1})
    report, _ = run_eval(tmp_path, dataset, LANGGRAPH, factory=agentic.AgenticMockClient)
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
        EVAL_SCENARIOS,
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


class LangChainUnconvertible:
    """A provider response arrives (and is recorded), but LangChain cannot convert it afterwards."""

    model = "claude-haiku-5-5"

    def create(self, *, system, messages, tools):
        good = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
        return SimpleNamespace(model_dump=lambda mode: good.model_dump(mode=mode))  # no .usage, no .content


def test_the_attempt_limit_refuses_a_call_before_it_is_sent():
    sent = []
    reply = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
    inner = SimpleNamespace(model="m", create=lambda **r: sent.append(r) or reply)
    rec = RecordingClient(inner, InvocationBudget(1))
    assert rec.create(system="s", messages=[], tools=[]) is reply
    with pytest.raises(InvocationLimitExceeded, match="invocation limit 1 reached; the call was not sent"):
        rec.create(system="s", messages=[], tools=[])
    assert len(sent) == 1 and len(rec.calls) == 1 and rec.refused  # the refused call was neither sent nor recorded


def test_a_live_run_stops_at_the_attempt_limit_as_a_fatal_stop(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=1), FakeLiveClient)
    assert report["stopped"] == "call limit 1 reached before q-none"  # the per-question pre-check stops first
    budget_report, _ = run_eval(
        tmp_path,
        dataset,
        RunConfig(generation="live", max_calls=1, pipeline="agentic", max_llm_calls=1),
        FakeLiveClient,
    )
    assert budget_report["api_calls"] == 1 and budget_report["usage"]["logical_invocations"] == 1


def test_a_refused_call_ends_the_run_as_fatal(tmp_path, dataset, stubbed, monkeypatch):
    class Tight(InvocationBudget):
        def __init__(self, limit):
            super().__init__(0)  # simulates a budget used up by calls this question could not foresee

    monkeypatch.setattr(evaluation, "InvocationBudget", Tight)
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=5), FakeLiveClient)
    assert report["stopped"] == "invocation limit 5 reached on q-total" and report["fatal"]
    assert report["questions"][0]["model_calls"] == [] and report["api_calls"] == 0


def test_usage_reconciles_after_a_conversion_failure(tmp_path, dataset, stubbed):
    report, _ = run_eval(
        tmp_path, dataset, RunConfig(generation="live", max_calls=6, pipeline="langgraph"), LangChainUnconvertible
    )
    q = report["grading"]["per_question"]["q-total"]
    assert report["questions"][0]["result"]["termination"] == "api_error" and report["fatal"]
    assert (q["usage"]["conversion_failures"], q["input_tokens"]) == (1, 1200)  # counted although not converted
    assert report["usage"]["input_tokens"] == 1200 and report["total_estimated_cost_usd"] == q["cost_usd"] > 0
    assert report["usage"]["incurred_est_cost_usd"] == report["usage"]["est_cost_usd"]


@pytest.mark.parametrize("error", [TimeoutError("timed out"), RuntimeError("529 overloaded")])
def test_failed_requests_are_counted_without_invented_usage(tmp_path, dataset, stubbed, error):
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=5), lambda: FakeLiveClient(error))
    u = report["usage"]
    assert (u["failed_requests"], u["usage_unknown_requests"], u["input_tokens"], u["est_cost_usd"]) == (1, 1, 0, 0.0)


def test_an_incompatible_baseline_manifest_is_refused(tmp_path, dataset, stubbed):
    baseline, path = run_eval(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    baseline["manifest"]["recorded"]["prompt_sha256"] = "0" * 64
    Path(path).write_text(json.dumps(baseline), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_sha256"):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            EVAL_SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            lambda p: ExtractiveMockClient(),
            dataset,
            tmp_path / "out",
            baseline=Path(path),
        )


class Retrying(FakeLiveClient):
    max_retries = 2


def test_a_standard_rag_failure_after_the_response_keeps_the_exchange_and_its_usage(tmp_path, dataset, stubbed):
    report, path = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Unconvertible)
    (q,) = report["questions"]  # the failing question is in the report: nothing was discarded
    failure = q["result"]["failure"]
    assert (failure["category"], failure["stage"], failure["error_type"]) == (
        "model_integration",
        "after_provider_response",
        "AttributeError",
    )
    assert q["result"]["outcome"] == "generation_failed" and len(q["model_calls"]) == 1
    assert report["fatal"] and report["stopped"].startswith("model_integration failure on q-total: ")
    u = report["grading"]["per_question"]["q-total"]["usage"]
    assert (u["provider_responses"], u["conversion_failures"], u["input_tokens"], u["output_tokens"]) == (
        1,
        1,
        1200,
        80,
    )
    assert report["usage"]["input_tokens"] == 1200 and report["total_estimated_cost_usd"] == u["est_cost_usd"] > 0
    assert report["invocation_budget"] == {"limit": 6, "used": 1, "remaining": 5}
    assert (u["derived_transport_attempts"], u["transport_basis"]) == (
        1,
        "derived (upper bound): SDK retries 0 observed on the client",
    )
    assert u["observed_http_attempts"] is None and report["status"] == "stopped" and report["not_run"] == ["q-none"]
    assert json.loads(path.read_text(encoding="utf-8"))["questions"][0]["result"]["failure"] == failure


def test_a_post_response_failure_stops_the_whole_comparison(tmp_path, dataset, stubbed):
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
        ds.load_questions(dataset),
        RunConfig(generation="live", max_calls=20, max_cost_usd=1.0),
        Settings(),
        lambda p: Unconvertible(),
        dataset,
        tmp_path / "out",
    )
    assert summary["runs"][0]["stopped"].startswith("model_integration failure")
    assert all(r.get("not_run", "").startswith("comparison stopped") for r in summary["runs"][1:])


@pytest.mark.parametrize(
    "scenario, category, stage",
    [
        ("before_any_call", "unexpected", "before_provider_response"),
        ("api_raised", "api", "before_provider_response"),
        ("limit", "invocation_limit", "before_provider_response"),
    ],
)
def test_failure_categories_are_preserved(tmp_path, dataset, stubbed, monkeypatch, scenario, category, stage):
    def fake_answer(*args, model_client, **options):
        if scenario == "api_raised":
            model_client.create(system="s", messages=[], tools=[])
        if scenario == "limit":
            raise evaluation.InvocationLimitExceeded("invocation limit 1 reached; the call was not sent")
        raise RuntimeError("boom")

    monkeypatch.setattr(evaluation, "answer", fake_answer)
    factory = (lambda: FakeLiveClient(TimeoutError("slow"))) if scenario == "api_raised" else FakeLiveClient
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), factory)
    failure = report["questions"][0]["result"]["failure"]
    assert (failure["category"], failure["stage"]) == (category, stage) and report["fatal"]
    u = report["usage"]
    assert (u["input_tokens"], u["est_cost_usd"]) == (0, 0.0)  # nothing invented for failed or unsent requests
    assert u["failed_requests"] == (1 if scenario == "api_raised" else 0)


def test_an_interrupt_keeps_the_running_questions_exchanges(tmp_path, dataset, stubbed, monkeypatch):
    def interrupted(*args, model_client, **options):
        model_client.create(system="s", messages=[], tools=[])
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "answer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    (q,) = saved["questions"]
    assert q["result"]["failure"]["category"] == "interrupted" and len(q["model_calls"]) == 1
    assert saved["usage"]["input_tokens"] == 1200 and saved["invocation_budget"]["used"] == 1


def test_live_evaluation_refuses_sdk_retries_and_reports_what_is_observable(tmp_path, dataset, stubbed):
    with pytest.raises(ValueError, match="requires SDK retries 0; the client has max_retries=2"):
        run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Retrying)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert saved["questions"] == [] and saved["api_calls"] == 0  # refused before any call
    ok, _ = run_eval(tmp_path / "ok", dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    assert ok["transport"] == {
        "sdk_max_retries": 0,
        "configured_sdk_max_retries": 0,
        "basis": "observed on the SDK client",
    }
    assert ok["usage"]["derived_transport_attempts"] == ok["usage"]["logical_invocations"] == 2
    assert ok["manifest"]["recorded"]["model"]["inference"]["observed_sdk_max_retries"] == 0
    unobservable, _ = run_eval(tmp_path / "u", dataset, RunConfig(generation="live", max_calls=6), FakeLiveClient)
    assert unobservable["transport"]["basis"] == "not observable on this client"
    # not observable on the client: derived only from the configured value, and labelled so
    assert unobservable["grading"]["per_question"]["q-total"]["usage"]["transport_basis"] == (
        "derived (upper bound): SDK retries 0 configured; not observed on the client"
    )
    assert unobservable["manifest"]["recorded"]["model"]["inference"]["observed_sdk_max_retries"] is None
    mock, _ = run_eval(tmp_path / "m", dataset)
    assert (
        mock["usage"]["derived_transport_attempts"] == 0
        and mock["transport"]["basis"] == "no transport: stand-in model"
    )


def test_the_live_client_exposes_the_sdks_retry_setting(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: SimpleNamespace(**options))
    assert llm.LiveClient(Settings(), timeout_s=60, max_retries=0).max_retries == 0
    assert evaluation.sdk_max_retries(SimpleNamespace(max_retries=True)) is None
    assert evaluation.sdk_max_retries(object()) is None


def test_recorded_transport_of_older_reports_and_derived_attempts():
    assert recorded_transport({"transport": {"sdk_max_retries": 0, "basis": "x"}})["basis"] == "x"
    assert recorded_transport({"config": {"generation": "mock"}})["basis"] == "no transport: stand-in model"
    assert recorded_transport({"config": {"generation": "live"}}) == {"sdk_max_retries": None, "basis": "not recorded"}
    configured = recorded_transport({"config": {"generation": "live", "sdk_max_retries": 0}})
    assert configured["basis"].startswith("configured in the report") and configured["sdk_max_retries"] is None
    assert configured["configured_sdk_max_retries"] == 0  # configured, never presented as observed
    assert transport_attempts(3, "replay", configured) == (
        3,
        "derived (upper bound): SDK retries 0 configured; not observed on the client",
    )
    assert transport_attempts(3, "live", {"sdk_max_retries": 2}) == (None, "unknown: SDK retries = 2")
    assert transport_attempts(3, "live", None) == (None, "unknown: SDK retries not recorded")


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


@pytest.fixture
def cli_paths(tmp_path, monkeypatch, dataset):
    monkeypatch.setattr(cli, "_index", lambda scenarios: ("qdrant", EMBEDDER, EVAL_SCENARIOS))
    monkeypatch.setattr(cli, "load_reranker", lambda: RERANKER)
    monkeypatch.setattr(cli, "default_telemetry_dir", lambda: tmp_path / "telemetry")
    return SimpleNamespace(root=tmp_path, dataset=dataset)


def test_an_unusable_destination_is_refused_before_any_model_invocation(tmp_path, dataset, stubbed):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    with pytest.raises(PersistenceError, match="is not writable.*no model was called"):
        run_evaluation(
            "qdrant",
            EMBEDDER,
            RERANKER,
            EVAL_SCENARIOS,
            load_questions(dataset),
            RunConfig(generation="live", max_calls=6),
            Settings(),
            Counting,
            dataset,
            blocker / "out",
        )
    assert Counting.made == 0


def test_a_failing_write_stops_before_the_next_invocation(tmp_path, dataset, stubbed, monkeypatch):
    real = evaluation.write_json_atomic
    writes = []

    def flaky(path, data):
        writes.append(path)
        if len(writes) == 2:  # the initial report was written; the first update fails
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(evaluation, "write_json_atomic", flaky)
    with pytest.raises(PersistenceError, match="no further model invocation"):
        run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Counting)
    assert Counting.made == 1  # the second question was never asked
    saved = json.loads(writes[0].read_text(encoding="utf-8"))
    assert saved["status"] == "running" and saved["not_run"] == ["q-total", "q-none"]


def test_reports_are_written_incrementally_and_never_overwrite(tmp_path, dataset, stubbed, monkeypatch):
    seen = []
    real = evaluation.write_json_atomic
    monkeypatch.setattr(
        evaluation, "write_json_atomic", lambda path, data: seen.append(len(data["questions"])) or real(path, data)
    )
    report, path = run_eval(tmp_path, dataset)
    assert seen == [0, 1, 2, 2] and report["status"] == "complete" and report["not_run"] == []
    assert not list(path.parent.glob("*.tmp"))
    first = new_report_path(tmp_path, "same.json")
    first.write_text("{}", encoding="utf-8")
    assert new_report_path(tmp_path, "same.json").name == "same-1.json"


def test_an_interruption_keeps_completed_and_running_questions(tmp_path, dataset, stubbed, monkeypatch):
    calls, real = [], evaluation.answer

    def second_interrupted(*args, **options):
        calls.append(1)
        if len(calls) == 2:
            options["model_client"].create(system="s", messages=[], tools=[])  # the response arrived, then interrupted
            raise KeyboardInterrupt
        return real(*args, **options)

    monkeypatch.setattr(evaluation, "answer", second_interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Counting)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert [q["id"] for q in saved["questions"]] == ["q-total", "q-none"] and saved["not_run"] == []
    assert saved["status"] == "interrupted" and saved["questions"][1]["result"]["failure"]["category"] == "interrupted"
    assert saved["usage"]["provider_responses"] == 2 and saved["invocation_budget"]["used"] == 2


def test_a_comparison_summary_survives_an_interruption(tmp_path, dataset, stubbed):
    def factory(pipeline):
        if pipeline == "agentic":
            raise KeyboardInterrupt
        return ExtractiveMockClient()

    with pytest.raises(KeyboardInterrupt):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            EVAL_SCENARIOS,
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


def test_comparison_persistence_failures(tmp_path, dataset, stubbed, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(PersistenceError):
        run_comparison(
            "qdrant",
            EMBEDDER,
            RERANKER,
            EVAL_SCENARIOS,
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
            EVAL_SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            lambda p: (_ for _ in ()).throw(KeyboardInterrupt),
            dataset,
            tmp_path / "out2",
        )


def test_a_baseline_is_graded_only_with_its_own_references(tmp_path, dataset, stubbed, monkeypatch):
    baseline, path = run_eval(tmp_path, dataset)
    summary, _ = run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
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
            EVAL_SCENARIOS,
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
        EVAL_SCENARIOS,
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
        EVAL_SCENARIOS,
        load_questions(changed),
        RunConfig(max_calls=0),
        Settings(),
        lambda p: ExtractiveMockClient(),
        changed,
        tmp_path / "cmp4",
        baseline=old,
    )
    assert unknown["runs"][0]["references"] == "unverifiable"  # labelled, never presented as the original


def test_an_incompatible_client_is_recorded_before_it_is_refused(tmp_path, dataset, stubbed):
    class Two(FakeLiveClient):
        max_retries = 2

    with pytest.raises(ClientConfigurationError):
        run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Two)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert saved["transport"]["sdk_max_retries"] == 2 and saved["transport"]["basis"] == "observed on the SDK client"
    assert saved["stopped"].startswith("refused: live evaluation requires SDK retries 0") and saved["fatal"]
    inference = saved["manifest"]["recorded"]["model"]["inference"]
    assert (inference["configured_sdk_max_retries"], inference["observed_sdk_max_retries"]) == (0, 2)


def test_the_runner_accepts_another_retrieval_backend_for_langgraph(tmp_path, dataset, stubbed):
    opened = []

    @contextlib.contextmanager
    def backend(scenario):
        opened.append(scenario.name)
        yield FakeBackend(stubbed.hits)

    report, _ = run_evaluation(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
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
            EVAL_SCENARIOS,
            load_questions(dataset),
            RunConfig(),
            Settings(),
            ExtractiveMockClient,
            dataset,
            tmp_path / "out",
            retrieval_backend=backend,
        )


def test_cli_mcp_retrieval_and_tracing(cli_paths, monkeypatch, stubbed, capsys):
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
    mcp = seen["retrieval_backend"](EVAL_SCENARIOS["s1"])
    assert mcp.name == "mcp (stdio)" and mcp.expected.top_k == 5 and mcp.expected.index == "memory"
    assert cli.main(["run", "--retrieval", "mcp", "--dataset", str(cli_paths.dataset)]) == 2
    assert "--retrieval mcp needs --pipeline langgraph" in capsys.readouterr().err


def test_defence_in_depth_for_baselines_and_partial_records(tmp_path, dataset, stubbed, monkeypatch):
    baseline, _ = run_eval(tmp_path, dataset)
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
            EVAL_SCENARIOS,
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
