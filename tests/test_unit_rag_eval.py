"""Unit tests: the RAG evaluation runner (run, grade, replay, revalidate) and its CLI.

Retrieval is stubbed (in-memory hits); models are the extractive mock or recording fakes. No API, no Qdrant.
"""

import json
from types import SimpleNamespace

import pytest
from test_unit_rag import INVOICE, SCENARIO, STATEMENT, message, ranked, tool

from ledger_wizard.config import Settings
from ledger_wizard.rag import cli, evaluation, pipeline
from ledger_wizard.rag.evaluation import (
    Question,
    RaisingClient,
    RecordingClient,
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
    {"id": "q-total", "scenario": "s1", "category": "identifier_amount", "question": "What is the total due?",
     "acceptable_statuses": ["answered"], "expected_answer": "SECRET-REFERENCE EUR 800.00",
     "expected_sources": ["D001"]},
    {"id": "q-none", "scenario": "s1", "category": "no_answer", "question": "Who approved payroll?",
     "acceptable_statuses": ["insufficient_evidence"], "expected_answer": "SECRET-REFERENCE not stated",
     "expected_sources": []},
]


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    return path


@pytest.fixture
def stubbed(monkeypatch):
    env = SimpleNamespace(hits=[ranked("D001", 0, len(INVOICE), 1), ranked("D003", 0, len(STATEMENT), 2)])

    def fake_retrieve(client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k,
                      chunking, collection):
        return RetrievalResult(mode, reranker is not None, env.hits, len(env.hits), {"retrieval": 1.0, "total": 1.0})

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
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
    return run_evaluation("qdrant", EMBEDDER, RERANKER, SCENARIOS, questions or load_questions(dataset), config,
                          Settings(), factory, dataset, tmp_path / "out")


# ------------------------------------------------------------------------ dataset


def test_generation_only_sees_questions_and_grading_loads_references(dataset):
    assert load_questions(dataset) == [Question("q-total", "s1", "identifier_amount", "What is the total due?"),
                                       Question("q-none", "s1", "no_answer", "Who approved payroll?")]
    assert load_references(dataset)["q-total"] == {"acceptable_statuses": ["answered"],
                                                   "expected_answer": "SECRET-REFERENCE EUR 800.00",
                                                   "expected_sources": ["D001"]}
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


def test_raising_client_replays_a_failure():
    with pytest.raises(RuntimeError, match="recorded failure: TimeoutError: slow"):
        RaisingClient("m", "TimeoutError: slow").create(system="s", messages=[], tools=[])


# ------------------------------------------------------------------------- runs


def test_mock_run_saves_everything_and_grades_after_generation(tmp_path, dataset, stubbed, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-never-recorded")
    report, path = run(tmp_path, dataset)
    assert path.parent == tmp_path / "out" and path.name.endswith("_mock_rag_eval.json")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(report))
    assert (saved["format"], saved["git_commit"], saved["api_calls"], saved["stopped"]) == (2, "abc1234", 0, "")
    assert saved["config"]["reranker"] == "fake-reranker" and saved["config"]["top_k"] == 5
    assert len(saved["prompt_sha256"]) == len(saved["dataset_sha256"]) == 64
    first = saved["questions"][0]
    assert first["result"]["citation_state"] == "verified" and first["model_calls"][0]["response"]["model"] == (
        "extractive-mock")
    requests = json.dumps([q["model_calls"] for q in saved["questions"]])
    assert "SECRET-REFERENCE" not in requests and "expected_sources" not in requests  # references never sent
    assert "sk-ant" not in path.read_text(encoding="utf-8")  # nor credentials
    summary = saved["grading"]["summary"]
    assert (summary["questions"], summary["required_sources_retrieved"], summary["answer_correctness"]) == (
        2, 2, "manual review required")
    assert saved["grading"]["per_question"]["q-total"]["status_acceptable"] is True


def test_live_run_respects_the_call_and_cost_limits(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=1), FakeLiveClient)
    assert report["api_calls"] == 1 and report["stopped"] == "call limit 1 reached before q-none"
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_cost_usd=0.001), FakeLiveClient)
    assert report["questions"] == [] and report["stopped"].startswith("cost limit $0.001 would be reached by q-total")
    report, _ = run(tmp_path, dataset, RunConfig(generation="live"), FakeLiveClient)
    assert report["api_calls"] == 2 and report["total_estimated_cost_usd"] == pytest.approx(
        2 * Settings().estimate_cost(1200, 80))


def test_live_run_stops_on_the_first_api_error_and_keeps_it(tmp_path, dataset, stubbed):
    report, path = run(tmp_path, dataset, RunConfig(generation="live"),
                       lambda: FakeLiveClient(error=PermissionError("billing disabled")))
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
    entries = [{"id": "q", "result": {"retrieval": None, "context": None, "answer": None,
                                      "citation_state": "not_applicable", "outcome": "retrieval_failed"}}]
    g = grade(entries, {"q": {"acceptable_statuses": ["answered"], "expected_answer": "x", "expected_sources": ["D1"]}})
    assert g["per_question"]["q"] == {"status": None, "status_acceptable": False, "required_sources_retrieved": False,
                                      "required_sources_in_context": False, "citation_state": "not_applicable",
                                      "outcome": "retrieval_failed"}
    assert g["summary"]["no_model_answer"] == 1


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
        "model request differs (prompt, tools, question or sources changed)"]


def test_same_request_but_different_result_is_not_reproduced(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    report["questions"][0]["result"]["citations"][0]["verified"] = False
    q = replay(report)["questions"][0]
    assert q["status"] == "not_reproduced" and q["differences"] == ["result differs: citations"]


def test_model_call_count_mismatches_are_diagnostic(tmp_path, dataset, stubbed):
    report, _ = run(tmp_path, dataset)
    report["questions"][0]["model_calls"] = []  # pretend the recording made no call
    assert replay(report)["questions"][0]["differences"][0] == (
        "the recorded run made no model call, the replay needed one")
    report, _ = run(tmp_path, dataset)
    stubbed.hits = []  # now retrieval finds nothing: the pipeline abstains without a call
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"][0] == (
        "the replay made no model call (retrieval or context differ)")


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
    calls = SimpleNamespace(indexed=[], runs=[], replays=[], live_clients=[], counts=None, changed=[])
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: Settings(rag_timeout_s=30.0)))
    monkeypatch.setattr(cli, "connect_memory", lambda: "memory")
    monkeypatch.setattr(cli, "load_embedder", lambda: EMBEDDER)
    monkeypatch.setattr(cli, "load_reranker", lambda: RERANKER)
    monkeypatch.setattr(cli, "load_scenario", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(cli, "index_scenario", lambda c, e, s, payload_index: calls.indexed.append(s.name))
    monkeypatch.setattr(cli, "load_questions", lambda path: [Question("a", "s1", "x", "q?"), Question("b", "s2", "x", "?")])
    monkeypatch.setattr(cli, "LiveClient", lambda s, timeout_s, max_retries: calls.live_clients.append(
        (timeout_s, max_retries)) or "LIVE")

    def fake_run(client, embedder, reranker, scenarios, questions, config, settings, make_client, dataset, out_dir):
        calls.runs.append((reranker, sorted(scenarios), [q.id for q in questions], config, make_client(), out_dir))
        summary = {"questions": len(questions), "status_acceptable": 1, "required_sources_retrieved": 1,
                   "required_sources_in_context": 1, "citations_all_verified": 1, "citation_free_abstentions": 0,
                   "citations_failed": 0, "answer_correctness": "manual review required"}
        return {"questions": questions, "api_calls": 0, "total_estimated_cost_usd": 0.0, "stopped": "",
                "grading": {"summary": summary}}, tmp_path / "r.json"

    def fake_replay(report, client, embedder, reranker, scenarios, settings):
        calls.replays.append((reranker, sorted(scenarios)))
        return {"replayed": 2, "counts": calls.counts or {"exact": 2, "diagnostic": 0, "not_reproduced": 0},
                "questions": [{"id": "a", "status": "exact", "differences": []},
                              {"id": "b", "status": "diagnostic", "differences": ["model request differs"]}]}

    monkeypatch.setattr(cli, "run_evaluation", fake_run)
    monkeypatch.setattr(cli, "replay_report", fake_replay)
    monkeypatch.setattr(cli, "revalidate_report", lambda report, scenarios: {"revalidated": 2, "changed": calls.changed})
    report = tmp_path / "saved.json"
    report.write_text(json.dumps({"config": {"rerank": "fake-reranker"}, "questions": [
        {"scenario": "s1"}, {"scenario": "s2"}]}), encoding="utf-8")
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
    assert cli.main(["run", "--live", "--authorize-live-api-calls", "--no-rerank", "--max-calls", "4",
                     "--out-dir", str(tmp_path)]) == 0
    reranker, _, ids, config, client, out_dir = cli_env.runs[0]
    assert (reranker, ids, client, out_dir) == (None, ["a", "b"], "LIVE", tmp_path)
    assert (config.generation, config.rerank, config.max_calls) == ("live", False, 4)
    assert cli_env.live_clients == [(30.0, 0)]


def test_cli_reports_a_stopped_run(cli_env, capsys, monkeypatch):
    original = cli.run_evaluation

    def stopped(*args):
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
