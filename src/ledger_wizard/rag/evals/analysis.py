"""Offline re-analysis of saved evaluation reports: no retrieval, no model call, no new inference.

Each saved report holds one question-run per dataset question for one configuration. Re-analysis regrades those
recorded runs with the current deterministic metrics, reads their recorded usage (labelled ``recorded``: incurred
when the run was made, not now), checks their provenance against what they recorded, and joins any annotation sets
for the same report. Several reports of the same 15 questions are different configurations of one small dataset,
not independent repeated trials.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ledger_wizard.rag.evals.annotations import AnnotationSet, summarize
from ledger_wizard.rag.evals.metrics import grade
from ledger_wizard.rag.evals.usage import report_prices, run_usage


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def describe(report: dict[str, Any]) -> dict[str, Any]:
    """The configuration a report recorded (missing fields stay None)."""
    cfg, st = report["config"], report["settings"]
    return {"pipeline": cfg.get("pipeline", "standard"), "top_k": cfg.get("top_k"), "mode": cfg.get("mode"),
            "rerank": cfg.get("rerank"), "candidates": cfg.get("candidates"), "generation": cfg.get("generation"),
            "model": st.get("model"), "created": report.get("created"), "git_commit": report.get("git_commit"),
            "manifest": "present" if report.get("manifest") else "absent (report predates manifests)",
            "questions": len(report["questions"]), "stopped": report.get("stopped") or ""}


def analyze_report(report: dict[str, Any], references: dict[str, dict[str, Any]], label: str,
                   annotation_sets: list[AnnotationSet] = (), report_name: str = "") -> dict[str, Any]:
    """Deterministic metrics, recorded usage and the annotations of one saved report."""
    graded = grade(report["questions"], references, report_prices(report["settings"]), "recorded")
    ids = [e["id"] for e in report["questions"]]
    annotations: dict[str, list[dict[str, Any]]] = {}
    for a in annotation_sets:
        if a.report == report_name:
            annotations.setdefault(a.evaluator.type, []).append(summarize(a, ids))
    return {"label": label, "report": report_name, "config": describe(report),
            "metrics": graded["summary"]["metrics"], "by_category": graded["summary"]["by_category"],
            "usage": run_usage([g["usage"] for g in graded["per_question"].values()],
                               report_prices(report["settings"])),
            "annotations": annotations, "failed_cases": failed_cases(report, graded)}


def failed_cases(report: dict[str, Any], graded: dict[str, Any]) -> list[dict[str, Any]]:
    """Question-runs that need a look: status mismatch, citation failure, infrastructure error or a non-submitted
    termination. Deterministic signals only; a run not listed here may still be factually wrong."""
    out = []
    for e in report["questions"]:
        g, res = graded["per_question"][e["id"]], e["result"]
        reasons = [r for r, hit in (("status mismatch", not g["status_acceptable"]),
                                    ("citation failure", g["citation_state"] == "failed"),
                                    ("infrastructure error", g["infrastructure_error"]),
                                    ("did not submit", g["termination"] not in (None, "submitted")),
                                    ("required sources missing from context",
                                     g["required_sources_in_context"] is False)) if hit]
        if reasons:
            out.append({"id": e["id"], "category": e.get("category"), "reasons": reasons, "status": g["status"],
                        "outcome": g["outcome"], "citation_state": g["citation_state"],
                        "citation_problems": res.get("citation_problems") or [], "termination": g["termination"],
                        "answer": (res.get("answer") or {}).get("answer", res.get("error", ""))[:400]})
    return out


def historical_comparison(runs: list[tuple[str, Path]], references: dict[str, dict[str, Any]],
                          annotation_sets: list[AnnotationSet] = ()) -> dict[str, Any]:
    """Several saved configurations of the same questions, side by side, with the practical trade-offs between
    retrieval depth and additional agentic calls (descriptive only: one recording per configuration)."""
    analyses = [analyze_report(load_report(p), references, label, annotation_sets, Path(p).name) for label, p in runs]
    rows = [{"label": a["label"], **{k: a["config"][k] for k in ("pipeline", "top_k", "questions")},
             "status_match": a["metrics"]["status_match"],
             "required_sources_in_context": a["metrics"]["required_sources_in_context"],
             "answers_citations_verified": a["metrics"]["answers_citations_verified"],
             "citations_structurally_valid": a["metrics"]["citations_structurally_valid"],
             "model_calls": a["usage"]["logical_invocations"], "input_tokens": a["usage"]["input_tokens"],
             "output_tokens": a["usage"]["output_tokens"], "est_cost_usd": a["usage"]["est_cost_usd"],
             "latency_ms": a["metrics"]["latency_ms"],
             "answer_quality": {kind: [s["correct"] for s in sets] for kind, sets in a["annotations"].items()}}
            for a in analyses]
    return {"runs": rows, "analyses": analyses, "trade_offs": trade_offs(rows),
            "note": ("One recorded run per configuration of the same 15 questions: differences describe these "
                     "recordings, not run-to-run variation, and support no claim of statistical significance. "
                     "Status match is not answer accuracy; answer quality comes from annotations, labelled by "
                     "evaluator type.")}


def trade_offs(rows: list[dict[str, Any]]) -> list[str]:
    """Agentic vs Standard at the same top-k: extra calls, tokens, cost and latency against coverage."""
    out = []
    by = {(r["pipeline"], r["top_k"]): r for r in rows}
    for top_k in sorted({r["top_k"] for r in rows}):
        std, agent = by.get(("standard", top_k)), by.get(("agentic", top_k))
        if not (std and agent):
            continue
        cov_s, cov_a = std["required_sources_in_context"], agent["required_sources_in_context"]
        out.append(
            f"top-k {top_k}: agentic used {agent['model_calls']} model calls vs {std['model_calls']}, "
            f"{agent['input_tokens']:,} vs {std['input_tokens']:,} input tokens, est. ${agent['est_cost_usd']:.4f} vs "
            f"${std['est_cost_usd']:.4f}, mean latency {agent['latency_ms']['mean']} vs {std['latency_ms']['mean']} "
            f"ms; required sources in context {cov_a['n']}/{cov_a['of']} vs {cov_s['n']}/{cov_s['of']}")
    return out
