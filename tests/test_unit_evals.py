"""Unit tests: the rag/evals package (usage accounting, metrics, annotations, judge, analysis), all offline.

The judge is exercised only with scripted responses: these tests check its mechanics, not the quality of any real
LLM judge.
"""

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from eval_support import (
    EMBEDDER,
    EVAL_SCENARIOS,
    PRICES,
    QUESTIONS,
    REFS,
    RERANKER,
    History,
    ann,
    aset,
    dataset_file,
    entry,
    response,
    run_eval,
    saved_report,
)

from ledger_wizard.config import Settings
from ledger_wizard.rag import cli
from ledger_wizard.rag.evals import analysis, usage
from ledger_wizard.rag.evals import dataset as ds
from ledger_wizard.rag.evals.annotations import (
    AnnotationSet,
    WorkflowDecision,
    agreement,
    candidate_fingerprint,
    check_identity,
    load_annotation_dir,
    load_annotation_set,
    load_decision_dir,
    report_candidates,
    report_fingerprint,
    summarize,
)
from ledger_wizard.rag.evals.metrics import grade, rate
from ledger_wizard.rag.evals.usage import question_usage
from ledger_wizard.rag.evaluation import RecordingClient, RunConfig, load_questions, run_comparison, run_evaluation
from ledger_wizard.rag.generation import ExtractiveMockClient

pytestmark = pytest.mark.unit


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


# --------------------------------------------------------------------------------------------- analysis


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


def test_cli_analyze_reanalyzes_saved_reports_offline(tmp_path, dataset, stubbed, capsys):
    _, std = run_eval(tmp_path / "a", dataset, RunConfig(), ExtractiveMockClient)
    _, agent = run_eval(tmp_path / "b", dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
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


def report_for(tmp_path, data, **extra):
    r = saved_report(
        entry(),
        entry(
            "q2",
            answer={"status": "insufficient_evidence", "answer": "n/a"},
            citations=[],
            citation_state="no_citations",
            outcome="insufficient_evidence",
        ),
    )
    return r | {"dataset_sha256": ds.sha256_text(Path(data).read_text(encoding="utf-8"))} | extra


def fingerprinted(kind, report, report_sha=None, evaluator=None, **labels):
    cands = report_candidates(report)
    return AnnotationSet(
        report="r.json",
        run_label="run",
        source="test",
        report_sha256=report_sha,
        evaluator={"type": kind, "id": evaluator or kind},
        annotations=[ann(q, labels.get(q, "correct")).model_copy(update={"candidate_sha256": cands[q]}) for q in cands],
    )


def test_post_response_failure_records_count_as_conversion_failures():
    e = entry(
        calls=[{"request": {}, "response": {"usage": {"input_tokens": 10, "output_tokens": 1}}}],
        outcome="generation_failed",
        failure={"stage": "after_provider_response"},
    )
    assert question_usage(e, PRICES, "live")["conversion_failures"] == 1


def test_references_must_be_the_ones_the_report_was_graded_with(tmp_path):
    data = dataset_file(tmp_path)
    report = report_for(tmp_path, data)
    same = ds.resolve_references(report, data)
    assert (same["status"], sorted(same["references"]), same["excluded"]) == ("original", ["q1", "q2"], [])
    original_text = data.read_text(encoding="utf-8")
    changed = dataset_file(tmp_path, q1={"expected_answer": "EUR 900"})  # a changed expected answer
    with pytest.raises(ds.ReferenceMismatch, match="changed since this report was graded"):
        ds.resolve_references(report, changed)
    regraded = ds.resolve_references(report, changed, regrade=True)
    assert regraded["status"] == "regraded" and regraded["references"]["q1"]["expected_answer"] == "EUR 900"
    from_git = ds.resolve_references(
        report, changed, history=History({report["dataset_sha256"]: ("c0ffee", original_text)})
    )
    assert (from_git["status"], from_git["version"]) == ("original_from_git", "c0ffee")
    assert from_git["references"]["q1"]["expected_answer"] == "EUR 800"


def test_question_identity_is_checked_not_just_the_id(tmp_path):
    data = dataset_file(tmp_path, q1={"question": "What was paid?"})  # the id q1 now means another question
    report = report_for(tmp_path, data)
    report["questions"].append(entry("q9"))
    out = ds.resolve_references(report, data)
    assert out["excluded"] == [
        {"id": "q1", "reason": "question id reused for a different question"},
        {"id": "q9", "reason": "unknown question id in the reference version"},
    ]
    assert list(out["references"]) == ["q2"]
    graded = analysis.analyze_report(report, out, "r", report_name="r.json")
    assert graded["metrics"]["questions"] == 1 and graded["usage"]["logical_invocations"] == 3


def test_reports_without_a_dataset_fingerprint(tmp_path):
    data = dataset_file(tmp_path)
    old = report_for(tmp_path, data)
    del old["dataset_sha256"]
    assert ds.resolve_references(old, data)["status"] == "unverifiable"
    via = ds.resolve_references(
        old | {"git_commit": "d2c6dca"}, data, history=History(commits={"d2c6dca": data.read_text(encoding="utf-8")})
    )
    assert (via["status"], via["version"]) == ("original_via_recorded_commit", "d2c6dca")
    dirty = ds.resolve_references(old | {"git_commit": "d2c6dca-dirty"}, data, history=History())
    assert dirty["status"] == "unverifiable"  # a dirty tree's dataset is not the committed one
    manifest_only = old | {"manifest": {"recorded": {"dataset": {"sha256": "f" * 64}}}}
    with pytest.raises(ds.ReferenceMismatch):
        ds.resolve_references(manifest_only, data)


def test_a_dataset_repeating_an_id_is_refused(tmp_path):
    data = tmp_path / "dup.json"
    q = {
        "id": "q1",
        "scenario": "s",
        "category": "c",
        "question": "What is due?",
        "acceptable_statuses": [],
        "expected_answer": "",
        "expected_sources": [],
    }
    data.write_text(json.dumps({"questions": [q, q]}), encoding="utf-8")
    with pytest.raises(ds.ReferenceMismatch, match="repeats a question id"):
        ds.resolve_references(report_for(tmp_path, data), data)


def test_git_history_reads_committed_versions(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    (repo / "evaluation").mkdir(parents=True)
    path = repo / "evaluation" / "q.json"
    path.write_text("now", encoding="utf-8")
    calls = []

    def fake_run(args, **kw):
        calls.append(args[3:])
        out = {"log": "c2\nc1\n", "show": "old" if args[-1].startswith("c1") else "now"}[args[3]]
        return SimpleNamespace(stdout=out)

    monkeypatch.setattr(ds.subprocess, "run", fake_run)
    history = ds.GitHistory(path, repo)
    assert history.by_sha256(ds.sha256_text("old")) == ("c1", "old") and history.by_sha256("none") is None
    assert history.at_commit("c2") == "now" and calls[0] == ["log", "--format=%H", "--", "evaluation/q.json"]
    outside = ds.GitHistory(tmp_path / "elsewhere.json", repo)
    assert outside.at_commit("c1") is None and outside.by_sha256("x") is None

    def fail(*a, **k):
        raise subprocess.SubprocessError("no git")

    monkeypatch.setattr(ds.subprocess, "run", fail)
    assert history.at_commit("c1") is None


def test_cli_analyze_refuses_changed_references_unless_regrading(tmp_path, dataset, stubbed, capsys):
    _, path = run_eval(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    changed = tmp_path / "changed.json"
    text = json.loads(dataset.read_text(encoding="utf-8"))
    text["questions"][0]["expected_answer"] = "changed"
    changed.write_text(json.dumps(text), encoding="utf-8")
    assert cli.main(["analyze", str(path), "--dataset", str(changed)]) == 2
    assert "changed since this report was graded" in capsys.readouterr().err
    assert cli.main(["analyze", str(path), "--dataset", str(changed), "--regrade"]) == 0
    assert "references regraded" in capsys.readouterr().out


def test_duplicate_annotations_are_rejected():
    with pytest.raises(ValueError, match="duplicate annotations for question ids: q1"):
        aset("human", ann("q1"), ann("q1"))


def test_identity_of_annotations_against_the_report(tmp_path):
    report = saved_report(entry(), entry("q2"))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    sha = report_fingerprint(path)
    cands = report_candidates(report)
    good = fingerprinted("llm_judge", report, sha)
    assert check_identity(good, cands, sha)["status"] == "verified"
    old = aset("assistant_review", ann("q1"), ann("q7"))  # an older transcription: no fingerprints
    ident = check_identity(old, cands, sha)
    assert (ident["status"], ident["unknown_question_ids"]) == ("partially_verifiable", ["q7"])
    other_report = check_identity(good, cands, "0" * 64)
    assert other_report["status"] == "incompatible" and "report fingerprint differs" in other_report["problems"][0]
    changed = copy.deepcopy(report)
    changed["questions"][0]["result"]["answer"]["answer"] = "EUR 9"
    assert check_identity(good, report_candidates(changed))["problems"] == ["q1: candidate fingerprint differs"]
    assert summarize(old, ["q1"])["excluded_unknown_ids"] == 1 and summarize(old, ["q1"])["annotated"] == 1
    assert candidate_fingerprint("q1", "Q", None) != candidate_fingerprint("q1", "Q", {"answer": ""})


def test_agreement_refuses_annotations_of_different_candidates(tmp_path):
    report = saved_report(entry(), entry("q2"))
    judge = fingerprinted("llm_judge", report, "a" * 64)
    claude = fingerprinted("assistant_review", report, "a" * 64, "claude-code")
    a = agreement(claude, judge, question_ids=["q1", "q2"])
    assert (a["identity"], a["pairs"]) == ("verified", 2)
    assert agreement(aset("assistant_review", ann("q1"), report="r.json"), judge)["identity"] == "partially_verifiable"
    with pytest.raises(ValueError, match="different reports"):
        agreement(aset("human", ann("q1"), report="other.json"), judge)
    with pytest.raises(ValueError, match="report fingerprints differ"):
        agreement(fingerprinted("human", report, "b" * 64), judge)
    changed = copy.deepcopy(report)
    changed["questions"][0]["result"]["answer"]["answer"] = "EUR 9"
    with pytest.raises(ValueError, match="q1: the two sets grade different candidate answers"):
        agreement(fingerprinted("human", changed, "a" * 64), judge)
    unknown = agreement(
        aset("human", ann("q1"), ann("zz")), aset("llm_judge", ann("q1"), ann("zz")), question_ids=["q1"]
    )
    assert unknown["shared_questions"] == 1


def test_analysis_keeps_assistant_evaluators_apart_and_drops_contradicting_sets(tmp_path):
    report = saved_report(entry(), entry("q2"))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    claude = aset("assistant_review", ann("q1"), ann("q2", "incorrect"))
    claude.evaluator.id = "claude-code"
    chatgpt = aset("assistant_review", ann("q1"), ann("q2", "partially_correct"))
    chatgpt.evaluator.id = "chatgpt"
    stale = fingerprinted("llm_judge", report, "0" * 64)
    refs = {
        "status": "original",
        "references": {
            "q1": {"acceptable_statuses": ["answered"], "expected_sources": []},
            "q2": {"acceptable_statuses": ["answered"], "expected_sources": []},
        },
        "excluded": [],
    }
    out = analysis.analyze_report(report, refs, "r", [claude, chatgpt, stale], "r.json", report_fingerprint(path))
    ((_, rows),) = out["annotations"].items()
    assert [(s["evaluator"]["id"], s["correct"]["n"], s["identity"]) for s in rows] == [
        ("claude-code", 1, "partially_verifiable"),
        ("chatgpt", 1, "partially_verifiable"),
    ]
    assert out["rejected_annotations"][0]["evaluator"]["type"] == "llm_judge"


def test_a_human_approval_is_a_workflow_decision_not_a_grade(tmp_path):
    decision = WorkflowDecision(
        report="r.json",
        question_id="turn-3",
        decision="approve",
        submitted_by="project owner",
        basis="assistant review (chatgpt) forwarded by the user",
        reason="supported by the invoice",
    )
    folder = tmp_path / "decisions"
    folder.mkdir()
    (folder / "d.json").write_text(decision.model_dump_json(), encoding="utf-8")
    assert load_decision_dir(folder) == [decision] and load_decision_dir(tmp_path / "none") == []
    with pytest.raises(ValueError):
        WorkflowDecision.model_validate(decision.model_dump() | {"correctness": "correct"})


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


def test_duplicate_question_ids_are_refused_everywhere(tmp_path, dataset, stubbed):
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
            EVAL_SCENARIOS,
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
            EVAL_SCENARIOS,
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
