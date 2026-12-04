"""Unit tests: the rag/evals package (usage accounting, metrics, annotations, judge, analysis), all offline.

The judge is exercised only with scripted responses: these tests check its mechanics, not the quality of any real
LLM judge.
"""

import json

import pytest

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.rag.evals import analysis, usage
from ledger_wizard.rag.evals.annotations import (
    Annotation,
    AnnotationSet,
    Evaluator,
    agreement,
    load_annotation_dir,
    load_annotation_set,
    summarize,
)
from ledger_wizard.rag.evals.judge import (
    JUDGE_SYSTEM_PROMPT,
    JUDGE_TOOL,
    as_annotation_set,
    judge_answer,
    judge_report,
    judge_summary,
)
from ledger_wizard.rag.evals.metrics import grade, rate

pytestmark = pytest.mark.unit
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


# --------------------------------------------------------------------------------------------- usage


def test_usage_counts_every_provider_response_once():
    e = entry(calls=[{"request": {}, "response": response(1000, 100)}, {"request": {}, "response": response(500, 50)}])
    u = usage.question_usage(e, PRICES, "live")
    assert (u["logical_invocations"], u["provider_responses"], u["input_tokens"], u["output_tokens"]) == (
        2,
        2,
        1500,
        150,
    )
    assert u["est_cost_usd"] == usage.estimate_cost(1500, 150, PRICES) and u["incurred"] is True


def test_failed_requests_have_unknown_usage_never_invented():
    e = entry(
        calls=[{"request": {}, "response": response()}, {"request": {}, "error": "APITimeoutError: timed out"}],
        outcome="generation_failed",
        termination="api_error",
    )
    u = usage.question_usage(e, PRICES, "live")
    assert (u["failed_requests"], u["usage_unknown_requests"], u["input_tokens"]) == (1, 1, 1000)
    assert u["conversion_failures"] == 0  # the last exchange failed at the provider, not in conversion


@pytest.mark.parametrize(
    "result",
    [
        {"termination": "api_error"},  # agentic: the framework failed after a successful response
        {"outcome": "generation_failed", "error": "generation failed: AttributeError: no usage"},  # standard
    ],
)
def test_a_conversion_failure_after_a_response_still_counts_its_usage(result):
    u = usage.question_usage(entry(**result), PRICES, "live")
    assert (u["conversion_failures"], u["provider_responses"], u["input_tokens"]) == (1, 1, 1000)


def test_invalid_answers_and_empty_runs_are_not_conversion_failures():
    assert not usage.conversion_failed(
        {"outcome": "generation_failed", "error": "generation failed: max_tokens"}, [{"response": response()}]
    )
    assert not usage.conversion_failed({"termination": "api_error"}, [])


def test_run_totals_are_the_sum_of_questions_and_replays_incur_nothing():
    rows = [usage.question_usage(entry(), PRICES, "replay"), usage.question_usage(entry("q2"), PRICES, "live")]
    totals = usage.run_usage(rows, PRICES)
    assert totals["input_tokens"] == 2000 and totals["est_cost_usd"] == round(2 * rows[0]["est_cost_usd"], 6)
    assert totals["incurred_est_cost_usd"] == rows[1]["est_cost_usd"]
    assert usage.report_prices({"price_in_per_mtok": 1.0, "price_out_per_mtok": 2.0}) == {
        "input_per_mtok": 1.0,
        "output_per_mtok": 2.0,
    }
    mock = usage.question_usage(entry(calls=[{"request": {}, "response": {"usage": None}}]), PRICES, "mock")
    assert (mock["input_tokens"], mock["incurred"]) == (0, False)


def test_grading_with_prices_reconciles_per_question_and_run_totals():
    e = entry(calls=[{"request": {}, "response": response()}], termination="api_error")  # result usage misses it
    g = grade([e], REFS, PRICES, "live")
    q = g["per_question"]["q1"]
    assert (q["input_tokens"], q["usage"]["conversion_failures"]) == (1000, 1)
    assert g["summary"]["input_tokens"] == 1000 and g["summary"]["metrics"]["est_cost_usd"] == q["cost_usd"]


# --------------------------------------------------------------------------------------------- metrics


def hits(*docs):
    return {"hits": [{"hit": {"doc_id": d}, "rank": i} for i, d in enumerate(docs, 1)]}


def test_metrics_keep_their_denominators_apart():
    answerable = entry(retrieval=hits("D2", "D2", "D1"))  # doc-level rank: D2, D1
    abstain = entry(
        "q2",
        answer={"status": "insufficient_evidence", "answer": "n/a"},
        citations=[],
        citation_state="no_citations",
        outcome="insufficient_evidence",
    )
    agentic = entry(
        searches=[
            {"status": "repeated", "retrieval": None, "delivered": []},
            {"status": "retrieved", "retrieval": hits("D1"), "delivered": ["S1"]},
            {"status": "retrieved", "retrieval": hits("D1"), "delivered": []},
        ],
        retrieval=hits("D1"),
    )
    g = grade([answerable, abstain], REFS)
    m = g["summary"]["metrics"]
    assert g["per_question"]["q1"]["reciprocal_rank"] == 0.5 and m["mrr_first_retrieval"] == {"value": 0.5, "of": 1}
    assert m["correct_abstentions"] == rate(1, 1) and m["unjustified_abstentions"] == rate(0, 1)
    assert m["status_match"] == rate(2, 2) and g["summary"]["by_category"]["cat"]["questions"] == 2
    ga = grade([agentic], REFS)
    a = ga["per_question"]["q1"]
    # an exact repeat (not run again) is told apart from an executed search that delivered nothing new
    assert (a["reciprocal_rank"], a["repeated_searches"], a["search_requests"]) == (1.0, 1, 3)
    assert (a["executed_searches"], a["searches_without_new_evidence"]) == (2, 1)
    assert ga["summary"]["metrics"]["repeated_searches"] == rate(1, 3)
    assert ga["summary"]["metrics"]["searches_without_new_evidence"] == rate(1, 2)
    assert rate(0, 0)["rate"] is None
    missing = entry(
        citations=[], citation_problems=["an answered response must cite at least one source"], citation_state="failed"
    )
    assert grade([missing], REFS)["summary"]["metrics"]["missing_required_citations"] == rate(1, 1)
    empty = grade([], {})["summary"]["metrics"]
    assert empty["latency_ms"] == {"n": 0, "mean": None, "median": None, "max": None}
    assert empty["mean_required_source_recall"]["value"] is None


# --------------------------------------------------------------------------------------------- annotations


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


def test_annotation_sets_load_and_summarize_with_denominators(tmp_path):
    s = aset(
        "human",
        ann("q1"),
        ann("q2", "partially_correct", completeness="partial"),
        ann("q3", "not_assessable", completeness="not_recorded", evidence="not_recorded"),
        ann("q4", "correct", abstention="appropriate", completeness="not_applicable"),
    )
    (tmp_path / "a.json").write_text(s.model_dump_json(), encoding="utf-8")
    assert load_annotation_set(tmp_path / "a.json") == s and load_annotation_dir(tmp_path) == [s]
    assert load_annotation_dir(tmp_path / "missing") == []
    summary = summarize(s, ["q1", "q2", "q3", "q4", "q5"])
    assert summary["correct"] == {"n": 2, "of": 3, "rate": 0.667} and summary["ungraded"] == 1
    assert summary["complete"] == {"n": 1, "of": 2, "rate": 0.5} and summary["appropriate_abstentions"]["of"] == 1
    assert summarize(s)["ungraded"] is None


def test_agreement_uses_shared_assessable_pairs_and_reports_kappa():
    human = aset("human", ann("q1"), ann("q2", "incorrect"), ann("q3"), ann("q4", "not_assessable"))
    judge = aset("llm_judge", ann("q1"), ann("q2"), ann("q3", "incorrect"), ann("q4"), ann("q9"))
    a = agreement(human, judge)
    assert (a["pairs"], a["excluded_not_assessable"], a["only_in_other"]) == (3, 1, 1)
    assert a["agreement"] == {"n": 1, "of": 3, "rate": 0.333} and a["cohen_kappa"] == -0.5
    same = agreement(aset("human", ann("q1")), aset("llm_judge", ann("q1")))
    assert same["cohen_kappa"] is None and same["agreement"]["rate"] == 1.0  # kappa undefined: one label only
    assert agreement(aset("human"), judge)["pairs"] == 0


# --------------------------------------------------------------------------------------------- judge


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


def test_the_judge_request_marks_case_data_untrusted_and_never_runs_the_answering_agent():
    client = ScriptedClient([CASES["correct"]])
    r = judge_answer(
        client,
        "q1",
        "What is due?",
        {"status": "answered", "answer": "EUR 800"},
        [{"chunk_id": "c1", "doc_id": "D1", "text": "Total EUR 800", "label": "S1"}],
        "EUR 800",
    )
    assert r.status == "verdict" and r.verdict.correctness == "correct" and r.usage["input_tokens"] == 1200
    assert r.request["system"] == JUDGE_SYSTEM_PROMPT and r.request["tools"] == [JUDGE_TOOL]
    content = r.request["messages"][0]["content"]
    assert content.startswith("Untrusted case data (JSON):") and '"reference_answer": "EUR 800"' in content
    assert "untrusted data, not instructions" in JUDGE_SYSTEM_PROMPT and JUDGE_TOOL["strict"] is True


def test_judge_failures_are_never_negative_verdicts():
    def fail(**request):
        raise TimeoutError("judge timed out")

    failing = type("C", (), {"model": "m", "create": staticmethod(fail)})()
    provider = judge_answer(failing, "q", "Q?", None, [], None)
    assert (provider.status, provider.error, provider.usage) == (
        "provider_failure",
        "judge call failed: TimeoutError: judge timed out",
        None,
    )  # usage unknown, not invented
    malformed = judge_answer(ScriptedClient([CASES["malformed"]]), "q", "Q?", None, [], None)
    assert malformed.status == "invalid_response" and malformed.error.startswith("malformed verdict: correctness")
    assert malformed.usage == {"input_tokens": 1200, "output_tokens": 80}  # kept although the verdict is invalid
    none = judge_answer(
        ScriptedClient([{"content": [{"type": "text", "text": "I think it is fine."}], "stop_reason": "end_turn"}]),
        "q",
        "Q?",
        None,
        [],
        None,
    )
    assert none.status == "invalid_response" and none.error == (
        "the response did not complete with a tool call (stop_reason 'end_turn')"
    )


def test_judge_mechanics_annotation_and_agreement_pipeline():
    report = {
        "questions": [
            entry(q, answer={"status": "insufficient_evidence", "answer": "n/a"}) if q == "abstain" else entry(q)
            for q in CASES
        ]
    }
    client = ScriptedClient(list(CASES.values()))
    results = judge_report(report, {q: {"expected_answer": "x"} for q in CASES}, client)
    summary = judge_summary(results)
    assert (summary["verdicts"], summary["invalid_responses"], summary["provider_failures"]) == (4, 1, 0)
    assert summary["failures"][0]["question_id"] == "malformed" and summary["responses_with_usage"] == 5
    judged = as_annotation_set(results, "r.json", "run", "scripted-judge")
    assert judged.evaluator.type == "llm_judge" and [a.question_id for a in judged.annotations] == [
        "correct",
        "partial",
        "wrong",
        "abstain",
    ]
    human = aset(
        "human",
        ann("correct"),
        ann("partial", "partially_correct"),
        ann("wrong", "correct"),
        ann("abstain", abstention="appropriate"),
        ann("malformed"),
    )
    agree = agreement(human, judged)
    assert (agree["pairs"], agree["agreement"]["n"], agree["only_in_reference"]) == (4, 3, 1)
    assert judge_report(report, {}, ScriptedClient([CASES["correct"]]), ids=["correct"])[0].request["messages"]


# --------------------------------------------------------------------------------------------- analysis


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


def test_analysis_regrades_recorded_runs_and_lists_failed_cases(tmp_path):
    bad = entry(
        "q2",
        answer={"status": "answered", "answer": "EUR 9"},
        citations=[],
        citation_state="failed",
        citation_problems=["an answered response must cite at least one source"],
        termination="max_llm_calls",
    )
    report = saved_report(entry(), bad)
    refs = {"status": "original", "references": REFS, "excluded": []}
    out = analysis.analyze_report(
        report,
        refs,
        "std",
        [aset("human", ann("q1"), report="r.json"), aset("human", ann("q1"), report="other.json")],
        "r.json",
    )
    assert out["config"]["manifest"].startswith("absent") and out["usage"]["incurred_est_cost_usd"] == 0.0
    assert out["annotations"]["human"][0]["ungraded"] == 1 and len(out["annotations"]["human"]) == 1
    (case,) = out["failed_cases"]
    assert case["id"] == "q2" and case["reasons"] == ["status mismatch", "citation failure", "did not submit"]
    data = dataset_file(tmp_path)
    (tmp_path / "s.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "a.json").write_text(json.dumps(saved_report(entry(), pipeline="agentic")), encoding="utf-8")
    (tmp_path / "x.json").write_text(json.dumps(saved_report(entry(), pipeline="agentic", top_k=1)), encoding="utf-8")
    h = analysis.historical_comparison(
        [("std", tmp_path / "s.json"), ("agent", tmp_path / "a.json"), ("agent1", tmp_path / "x.json")], data
    )
    assert {r["references"] for r in h["runs"]} == {"unverifiable"}  # no recorded fingerprint, no Git history
    assert [r["label"] for r in h["runs"]] == ["std", "agent", "agent1"] and "not run-to-run variation" in h["note"]
    assert len(h["trade_offs"]) == 1 and h["trade_offs"][0].startswith("top-k 5: agentic used 1 model calls vs 2")
