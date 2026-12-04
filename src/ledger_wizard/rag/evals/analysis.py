"""Offline re-analysis of saved evaluation reports: no retrieval, no model call, no new inference.

Each saved report holds one question-run per dataset question for one configuration. Re-analysis regrades those
recorded runs with the current deterministic metrics, reads their recorded usage (labelled ``recorded``: incurred
when the run was made, not now), checks their provenance against what they recorded, and joins any annotation sets
for the same report. Several reports of the same 15 questions are different configurations of one small dataset,
not independent repeated trials.

13.1: references come from ``dataset.resolve_references`` (the recorded dataset version, or an explicit, labelled
regrading; questions whose identity changed are excluded), and annotation sets are joined only when their report
and candidate fingerprints do not contradict the report (``annotations.check_identity``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ledger_wizard.rag.evals.annotations import (
    AnnotationSet,
    check_identity,
    report_candidates,
    report_fingerprint,
    summarize,
)
from ledger_wizard.rag.evals.dataset import DATASET, resolve_references
from ledger_wizard.rag.evals.metrics import grade
from ledger_wizard.rag.evals.usage import question_usage, recorded_transport, report_prices, run_usage


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def describe(report: dict[str, Any]) -> dict[str, Any]:
    """The configuration a report recorded (missing fields stay None)."""
    cfg, st = report["config"], report["settings"]
    return {
        "pipeline": cfg.get("pipeline", "standard"),
        "top_k": cfg.get("top_k"),
        "mode": cfg.get("mode"),
        "rerank": cfg.get("rerank"),
        "candidates": cfg.get("candidates"),
        "generation": cfg.get("generation"),
        "model": st.get("model"),
        "created": report.get("created"),
        "git_commit": report.get("git_commit"),
        "manifest": "present" if report.get("manifest") else "absent (report predates manifests)",
        "questions": len(report["questions"]),
        "stopped": report.get("stopped") or "",
    }


def analyze_report(
    report: dict[str, Any],
    references: dict[str, Any],
    label: str,
    annotation_sets: list[AnnotationSet] = (),
    report_name: str = "",
    report_sha256: str | None = None,
) -> dict[str, Any]:
    """Deterministic metrics, recorded usage and the annotations of one saved report. ``references`` is the result of
    ``dataset.resolve_references`` for this report: only questions whose identity it confirmed are graded."""
    prices, transport = report_prices(report["settings"]), recorded_transport(report)
    graded_entries = [e for e in report["questions"] if e["id"] in references["references"]]
    graded = grade(graded_entries, references["references"], prices, "recorded", transport)
    ids = [e["id"] for e in report["questions"]]
    candidates = report_candidates(report)
    annotations: dict[str, list[dict[str, Any]]] = {}
    rejected = []
    for a in annotation_sets:
        if a.report != report_name:
            continue
        identity = check_identity(a, candidates, report_sha256)
        if identity["status"] == "incompatible":
            rejected.append({"evaluator": a.evaluator.model_dump(), "problems": identity["problems"]})
            continue
        annotations.setdefault(a.evaluator.type, []).append(summarize(a, ids) | {"identity": identity["status"]})
    return {
        "label": label,
        "report": report_name,
        "config": describe(report),
        "references": {k: v for k, v in references.items() if k != "references"},
        "metrics": graded["summary"]["metrics"],
        "by_category": graded["summary"]["by_category"],
        "usage": run_usage([question_usage(e, prices, "recorded", transport) for e in report["questions"]], prices),
        "annotations": annotations,
        "rejected_annotations": rejected,
        "failed_cases": failed_cases(graded_entries, graded),
    }


def failed_cases(entries: list[dict[str, Any]], graded: dict[str, Any]) -> list[dict[str, Any]]:
    """Question-runs that need a look: status mismatch, citation failure, infrastructure error or a non-submitted
    termination. Deterministic signals only; a run not listed here may still be factually wrong."""
    out = []
    for e in entries:
        g, res = graded["per_question"][e["id"]], e["result"]
        reasons = [
            r
            for r, hit in (
                ("status mismatch", not g["status_acceptable"]),
                ("citation failure", g["citation_state"] == "failed"),
                ("infrastructure error", g["infrastructure_error"]),
                ("did not submit", g["termination"] not in (None, "submitted")),
                ("required sources missing from context", g["required_sources_in_context"] is False),
            )
            if hit
        ]
        if reasons:
            out.append(
                {
                    "id": e["id"],
                    "category": e.get("category"),
                    "reasons": reasons,
                    "status": g["status"],
                    "outcome": g["outcome"],
                    "citation_state": g["citation_state"],
                    "citation_problems": res.get("citation_problems") or [],
                    "termination": g["termination"],
                    "answer": (res.get("answer") or {}).get("answer", res.get("error", ""))[:400],
                }
            )
    return out


def historical_comparison(
    runs: list[tuple[str, Path]],
    dataset: Path = DATASET,
    annotation_sets: list[AnnotationSet] = (),
    regrade: bool = False,
    history: Any = None,
) -> dict[str, Any]:
    """Several saved configurations of the same questions, side by side, with the practical trade-offs between
    retrieval depth and additional agentic calls (descriptive only: one recording per configuration). Each report
    is graded with the references it was graded with (``resolve_references``; raises if they changed and
    ``regrade`` is not set)."""
    analyses = []
    for label, p in runs:
        report = load_report(p)
        analyses.append(
            analyze_report(
                report,
                resolve_references(report, dataset, regrade, history),
                label,
                annotation_sets,
                Path(p).name,
                report_fingerprint(p),
            )
        )
    rows = [
        {
            "label": a["label"],
            **{k: a["config"][k] for k in ("pipeline", "top_k", "questions")},
            "status_match": a["metrics"]["status_match"],
            "required_sources_in_context": a["metrics"]["required_sources_in_context"],
            "answers_citations_verified": a["metrics"]["answers_citations_verified"],
            "citations_structurally_valid": a["metrics"]["citations_structurally_valid"],
            "model_calls": a["usage"]["logical_invocations"],
            "input_tokens": a["usage"]["input_tokens"],
            "output_tokens": a["usage"]["output_tokens"],
            "est_cost_usd": a["usage"]["est_cost_usd"],
            "latency_ms": a["metrics"]["latency_ms"],
            "references": a["references"]["status"],
            "answer_quality": {
                kind: [
                    s["correct"]
                    | {
                        "evaluator": s["evaluator"]["id"],
                        "annotated": s["annotated"],
                        "stated_totals": s["stated_totals"],
                    }
                    for s in sets
                ]
                for kind, sets in a["annotations"].items()
            },
        }
        for a in analyses
    ]
    return {
        "runs": rows,
        "analyses": analyses,
        "trade_offs": trade_offs(rows),
        "note": (
            "One recorded run per configuration of the same 15 questions: differences describe these "
            "recordings, not run-to-run variation, and support no claim of statistical significance. "
            "Status match is not answer accuracy; answer quality comes from annotations, labelled by "
            "evaluator type."
        ),
    }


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
            f"ms; required sources in context {cov_a['n']}/{cov_a['of']} vs {cov_s['n']}/{cov_s['of']}"
        )
    return out
