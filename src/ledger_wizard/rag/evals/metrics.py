"""Deterministic metrics for saved RAG question-runs, each with an explicit denominator.

What these measure and what they do not:

* **status match** compares the submitted status with the acceptable statuses. It is not answer accuracy.
* **required-source recall / coverage** compares *documents* retrieved or delivered with the reference's expected
  sources, over answerable questions only (questions with expected sources); it says nothing about the answer.
* **reciprocal rank** is the doc-level rank of the first required document in the first retrieval (Standard RAG:
  its one retrieval; agentic: the first executed search).
* **citation validity** is structural (quote at the stated offsets of a delivered chunk); a valid citation does not
  show semantic support, and a missing required citation is an answer-level failure even with zero citations.
* **abstentions**: correct abstentions over questions whose reference expects one; unjustified abstentions over
  questions where abstaining is not acceptable. The two denominators are never mixed.
* calls and searches, three kinds kept apart: **repeated searches** (exact repeats after normalising the query and
  filter: not run again; over search requests), **searches without new evidence** (executed, but every hit was
  already shown, omitted for the budget, or nothing was found; over executed searches) and **searches whose new
  evidence was never delivered** (pending excerpts that no later model request carried; over executed searches);
  terminations, infrastructure errors, tokens, cost and latency.
* ``answers_citations_verified`` is over model answers, including citation-free abstentions (which have nothing
  to verify); ``citations_structurally_valid`` is over individual citations.

Answer correctness, completeness and evidence support need annotations (``annotations``) or a judge (``judge``).
"""

from __future__ import annotations

import statistics
from typing import Any

from ledger_wizard.rag.evals.usage import question_usage


def citation_state(res: dict[str, Any]) -> str:
    """``RagResult.citation_state`` of a saved result; derived the same way for reports written before the field
    was saved (Checkpoint 8.1)."""
    if "citation_state" in res:
        return res["citation_state"]
    if res["decided_by"] != "model":
        return "not_applicable"
    return "failed" if res["citation_problems"] else ("verified" if res["citations"] else "no_citations")


def rate(numerator: int, denominator: int) -> dict[str, Any]:
    """A count with its denominator; the rate is None when nothing could be measured (never 0% of nothing)."""
    return {"n": numerator, "of": denominator, "rate": round(numerator / denominator, 3) if denominator else None}


def _first_retrieval(res: dict[str, Any]) -> list[str]:
    searches = res.get("searches")
    if searches is None:
        hits = (res.get("retrieval") or {}).get("hits", [])
    else:
        first = next((s for s in searches if s.get("retrieval")), None)
        hits = (first or {}).get("retrieval", {}).get("hits", []) if first else []
    ranked: list[str] = []
    for h in hits:
        if h["hit"]["doc_id"] not in ranked:
            ranked.append(h["hit"]["doc_id"])
    return ranked


def question_metrics(
    e: dict[str, Any],
    ref: dict[str, Any],
    prices: dict[str, float] | None,
    execution: str,
    transport: dict[str, Any] | None = None,
) -> dict[str, Any]:
    res = e["result"]
    retrieved = {h["hit"]["doc_id"] for h in (res.get("retrieval") or {}).get("hits", [])}
    sources = (res.get("context") or {}).get("sources", [])
    in_context = {s["doc_id"] for s in sources}
    needed = set(ref["expected_sources"])
    status = (res.get("answer") or {}).get("status")
    gen = res.get("generation") or {}
    searches = res.get("searches")  # agentic only
    acceptable = ref["acceptable_statuses"]
    first = _first_retrieval(res)
    rank = next((i for i, d in enumerate(first, 1) if d in needed), None)
    citations = res.get("citations") or []
    out = {
        "status": status,
        "status_acceptable": status in acceptable,
        "abstention_expected": "answered" not in acceptable and "insufficient_evidence" in acceptable,
        "answerable": "answered" in acceptable,
        "abstention_acceptable": "insufficient_evidence" in acceptable,
        # None = not applicable (no required source): excluded from coverage denominators
        "required_sources_retrieved": needed <= retrieved if needed else None,
        "required_sources_in_context": needed <= in_context if needed else None,
        "required_source_recall": round(len(needed & retrieved) / len(needed), 3) if needed else None,
        "reciprocal_rank": (round(1 / rank, 3) if rank else 0.0) if needed else None,
        "citation_state": citation_state(res),
        "outcome": res["outcome"],
        "termination": res.get("termination"),
        "citations": len(citations),
        "citations_verified": sum(bool(c.get("verified")) for c in citations),
        "missing_required_citation": any("must cite" in p for p in res.get("citation_problems") or []),
        "infrastructure_error": res["outcome"] == "retrieval_failed"
        and "NoSearchableTermsError" not in res.get("error", ""),
        "unique_documents": len(in_context),
        "unique_chunks": len({s["chunk_id"] for s in sources}),
        "undelivered_chunks": len(res.get("undelivered") or []),  # agentic: retrieved, never sent
        "context_estimated_tokens": sum(s["estimated_tokens"] for s in sources),
        "retrieval_calls": (
            1 if searches is None else sum(s["status"] in ("retrieved", "no_terms", "failed") for s in searches)
        ),
        "search_requests": 1 if searches is None else len(searches),  # incl. repeated, invalid, refused
        "repeated_searches": 0 if searches is None else sum(s["status"] == "repeated" for s in searches),
        "executed_searches": 0 if searches is None else sum(s["status"] == "retrieved" for s in searches),
        "searches_without_new_evidence": 0
        if searches is None
        else sum(s["status"] == "retrieved" and not s.get("delivered") and not s.get("undelivered") for s in searches),
        "searches_with_undelivered_evidence": 0
        if searches is None
        else sum(s["status"] == "retrieved" and bool(s.get("undelivered")) for s in searches),
        "llm_calls": len(e["model_calls"]),
        "latency_ms": res["timings_ms"].get("total", 0.0),
    }
    if prices is None:  # reports graded without prices (older callers): the result's own usage
        out |= {
            "input_tokens": gen.get("input_tokens", 0),
            "output_tokens": gen.get("output_tokens", 0),
            "cost_usd": gen.get("est_cost_usd", 0.0),
        }
    else:  # authoritative: the recorded provider responses (see usage.py)
        usage = question_usage(e, prices, execution, transport)
        out |= {
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cost_usd": usage["est_cost_usd"],
            "usage": usage,
        }
    return out


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


def metric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Rates with numerators and denominators for a set of per-question metrics."""
    must_answer = [g for g in rows if not g["abstention_acceptable"]]
    with_sources = [g for g in rows if g["required_sources_retrieved"] is not None]
    abstain = [g for g in rows if g["abstention_expected"]]
    model_answers = [g for g in rows if g["citation_state"] != "not_applicable"]
    return {
        "questions": len(rows),
        "status_match": rate(sum(g["status_acceptable"] for g in rows), len(rows)),
        "required_sources_retrieved": rate(
            sum(g["required_sources_retrieved"] is True for g in with_sources), len(with_sources)
        ),
        "required_sources_in_context": rate(
            sum(g["required_sources_in_context"] is True for g in with_sources), len(with_sources)
        ),
        "mean_required_source_recall": {
            "value": round(statistics.fmean([g["required_source_recall"] for g in with_sources]), 3)
            if with_sources
            else None,
            "of": len(with_sources),
        },
        "mrr_first_retrieval": {
            "value": round(statistics.fmean([g["reciprocal_rank"] for g in with_sources]), 3) if with_sources else None,
            "of": len(with_sources),
        },
        "answers_citations_verified": rate(
            sum(g["citation_state"] == "verified" for g in model_answers), len(model_answers)
        ),
        "answer_citation_failures": rate(
            sum(g["citation_state"] == "failed" for g in model_answers), len(model_answers)
        ),
        "missing_required_citations": rate(
            sum(g["missing_required_citation"] for g in model_answers), len(model_answers)
        ),
        "citations_structurally_valid": rate(
            sum(g["citations_verified"] for g in rows), sum(g["citations"] for g in rows)
        ),
        "correct_abstentions": rate(sum(g["status_acceptable"] for g in abstain), len(abstain)),
        "unjustified_abstentions": rate(
            sum(g["status"] == "insufficient_evidence" for g in must_answer), len(must_answer)
        ),
        "infrastructure_errors": rate(sum(g["infrastructure_error"] for g in rows), len(rows)),
        "repeated_searches": rate(sum(g["repeated_searches"] for g in rows), sum(g["search_requests"] for g in rows)),
        "searches_without_new_evidence": rate(
            sum(g["searches_without_new_evidence"] for g in rows), sum(g["executed_searches"] for g in rows)
        ),
        "searches_with_undelivered_evidence": rate(
            sum(g["searches_with_undelivered_evidence"] for g in rows), sum(g["executed_searches"] for g in rows)
        ),
        "llm_calls": sum(g["llm_calls"] for g in rows),
        "retrieval_calls": sum(g["retrieval_calls"] for g in rows),
        "input_tokens": sum(g["input_tokens"] for g in rows),
        "output_tokens": sum(g["output_tokens"] for g in rows),
        "est_cost_usd": round(sum(g["cost_usd"] for g in rows), 6),
        "latency_ms": _distribution([g["latency_ms"] for g in rows]),
    }


def grade(
    entries: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    prices: dict[str, float] | None = None,
    execution: str = "live",
    transport: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structural grading after generation. Answer correctness and citation relevance stay with annotations.

    With ``prices`` (a report's recorded prices), per-question tokens and costs come from the recorded provider
    responses, so they reconcile with the run totals even when a response was not converted afterwards."""
    ids = [e["id"] for e in entries]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:  # a second entry would silently replace the first grade and skew the denominators
        raise ValueError(f"duplicate question ids in the graded entries: {', '.join(duplicates)}")
    per_question = {e["id"]: question_metrics(e, references[e["id"]], prices, execution, transport) for e in entries}
    rows = list(per_question.values())
    states = [g["citation_state"] for g in rows]

    def total(key: str) -> float:
        return round(sum(g[key] for g in rows), 6)

    def mean(key: str) -> float:
        return round(total(key) / len(rows), 2) if rows else 0.0

    abstain = [g for g in rows if g["abstention_expected"]]
    terminations: dict[str, int] = {}
    for g in rows:
        if g["termination"]:
            terminations[g["termination"]] = terminations.get(g["termination"], 0) + 1
    categories: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        categories.setdefault(e.get("category", "unknown"), []).append(per_question[e["id"]])
    return {
        "per_question": per_question,
        "summary": {
            "questions": len(per_question),
            "status_acceptable": sum(g["status_acceptable"] for g in rows),
            "required_sources_questions": sum(g["required_sources_retrieved"] is not None for g in rows),
            "required_sources_retrieved": sum(g["required_sources_retrieved"] is True for g in rows),
            "required_sources_in_context": sum(g["required_sources_in_context"] is True for g in rows),
            "abstention_questions": len(abstain),
            "correct_abstentions": sum(g["status_acceptable"] for g in abstain),
            "abstained_on_answerable": sum(
                g["status"] == "insufficient_evidence" and not g["abstention_acceptable"] for g in rows
            ),
            "citations_all_verified": states.count("verified"),
            "citation_free_abstentions": states.count("no_citations"),
            "citations_failed": states.count("failed"),
            "no_model_answer": states.count("not_applicable"),
            "limit_reached": sum(g["outcome"] == "limit_reached" for g in rows),
            "terminations": terminations,
            "retrieval_calls": total("retrieval_calls"),
            "search_requests": total("search_requests"),
            "llm_calls": total("llm_calls"),
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "cost_usd": total("cost_usd"),
            "mean_unique_documents": mean("unique_documents"),
            "mean_unique_chunks": mean("unique_chunks"),
            "mean_context_estimated_tokens": mean("context_estimated_tokens"),
            "mean_latency_ms": mean("latency_ms"),
            "answer_correctness": "manual review required",
            "citation_relevance": "manual review required",
            "metrics": metric_summary(rows),
            "by_category": {c: metric_summary(r) for c, r in sorted(categories.items())},
        },
    }
