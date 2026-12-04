"""Test doubles for the evaluation runner and the evals package: a two-question dataset, stubbed retrieval
(``dataset``, ``stubbed``), fake live clients, synthetic reports, annotations and judge verdicts."""

import json
from types import SimpleNamespace

import pytest
from rag_support import INVOICE, SCENARIO, STATEMENT, message, ranked, tool

from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, cli, evaluation, pipeline
from ledger_wizard.rag.evals.annotations import Annotation, AnnotationSet, Evaluator
from ledger_wizard.rag.evaluation import Question, RunConfig, load_questions, run_evaluation
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.search import RetrievalResult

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


EVAL_SCENARIOS = {"s1": SCENARIO}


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


def run_eval(tmp_path, dataset, config=RunConfig(), factory=ExtractiveMockClient, questions=None):
    return run_evaluation(
        "qdrant",
        EMBEDDER,
        RERANKER,
        EVAL_SCENARIOS,
        questions or load_questions(dataset),
        config,
        Settings(),
        factory,
        dataset,
        tmp_path / "out",
    )


PRICES = {"input_per_mtok": 0.1, "output_per_mtok": 0.5}


def response(input_tokens=1000, output_tokens=100):
    return {
        "content": [],
        "stop_reason": "tool_use",
        "model": "m",
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


def entry(qid="q1", calls=None, **result):
    base = {
        "outcome": "answered",
        "decided_by": "model",
        "answer": {"status": "answered", "answer": "EUR 800"},
        "citations": [{"chunk_id": "c1", "verified": True}],
        "citation_problems": [],
        "retrieval": None,
        "context": {
            "sources": [
                {"label": "S1", "chunk_id": "c1", "doc_id": "D1", "text": "Total EUR 800", "estimated_tokens": 5}
            ]
        },
        "generation": {"input_tokens": 1, "output_tokens": 1, "est_cost_usd": 0.0},
        "timings_ms": {"total": 10.0},
    }
    return {
        "id": qid,
        "scenario": "s",
        "category": "cat",
        "question": "What is due?",
        "model_calls": [{"request": {}, "response": response()}] if calls is None else calls,
        "result": base | result,
    }


REFS = {
    "q1": {"acceptable_statuses": ["answered"], "expected_answer": "EUR 800", "expected_sources": ["D1"]},
    "q2": {"acceptable_statuses": ["insufficient_evidence"], "expected_answer": "not stated", "expected_sources": []},
}


def ann(qid, correctness="correct", **kw):
    return Annotation(
        question_id=qid,
        correctness=correctness,
        completeness=kw.get("completeness", "complete"),
        evidence_support=kw.get("evidence", "supported"),
        abstention=kw.get("abstention", "not_applicable"),
        explanation="x",
    )


def aset(kind, *rows, report="r.json"):
    return AnnotationSet(
        report=report, run_label="run", evaluator=Evaluator(type=kind, id=kind), source="test", annotations=list(rows)
    )


def verdict(**overrides):
    v = {
        "correctness": "correct",
        "completeness": "complete",
        "evidence_support": "supported",
        "abstention": "not_applicable",
        "explanation": "Matches the invoice total.",
    } | overrides
    return {
        "content": [{"type": "tool_use", "id": "j", "name": "submit_verdict", "input": v}],
        "usage": {"input_tokens": 1200, "output_tokens": 80},
    }


CASES = {  # scripted verdicts for the five mechanics cases (not empirical judge quality)
    "correct": verdict(),
    "partial": verdict(
        correctness="partially_correct",
        completeness="partial",
        evidence_support="partially_supported",
        explanation="Amount right, payment date missing.",
    ),
    "wrong": verdict(
        correctness="incorrect",
        completeness="incomplete",
        evidence_support="unsupported",
        explanation="States one roll; there are two.",
    ),
    "abstain": verdict(
        completeness="not_applicable",
        evidence_support="not_applicable",
        abstention="appropriate",
        explanation="Nothing in the evidence answers it.",
    ),
    "malformed": verdict(correctness="mostly"),
}


def dataset_file(tmp_path, refs=REFS, **changes):
    """A dataset file whose questions match ``entry()`` (scenario "s", "What is due?"), with optional changes."""
    questions = [
        {"id": q, "scenario": "s", "category": "cat", "question": "What is due?"} | r | changes.get(q, {})
        for q, r in refs.items()
    ]
    path = tmp_path / "questions.json"
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return path


def saved_report(*entries, pipeline="standard", top_k=5):
    return {
        "config": {
            "pipeline": pipeline,
            "top_k": top_k,
            "mode": "hybrid",
            "rerank": True,
            "candidates": 20,
            "generation": "live",
        },
        "settings": {"model": "m", "price_in_per_mtok": 0.1, "price_out_per_mtok": 0.5},
        "created": "2026-12-01",
        "git_commit": "abc",
        "questions": list(entries),
    }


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


AGENTIC = RunConfig(pipeline="agentic")


LANGGRAPH = RunConfig(pipeline="langgraph")


class Unconvertible:
    """A provider response arrives (and is recorded), but has no usage/content the pipeline can process."""

    model = "claude-haiku-5-5"
    max_retries = 0

    def create(self, *, system, messages, tools):
        good = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
        return SimpleNamespace(model_dump=lambda mode: good.model_dump(mode=mode))


class NoRetries(FakeLiveClient):
    max_retries = 0


class History:
    def __init__(self, versions=(), commits=None):
        self.versions, self.commits = dict(versions), commits or {}

    def by_sha256(self, digest):
        return self.versions.get(digest)

    def at_commit(self, commit):
        return self.commits.get(commit)
