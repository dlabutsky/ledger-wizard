"""Read-only evaluation and observability views: saved evaluation reports, annotations, provenance and local OpenTelemetry spans."""

from __future__ import annotations

import streamlit as st

from ledger_wizard.observability import default_dir as default_telemetry_dir
from ledger_wizard.observability import review_phases, span_rows, traces
from ledger_wizard.rag.evals.analysis import analyze_report, describe, load_report
from ledger_wizard.rag.evals.annotations import load_annotation_dir, load_decision_dir, report_fingerprint
from ledger_wizard.rag.evals.dataset import DATASET, GitHistory, ReferenceMismatch, resolve_references
from ledger_wizard.rag.evaluation import default_out_dir
from ledger_wizard.telemetry import load_spans


def fraction(r: dict | None) -> str:
    """'n/of (rate%)' with its denominator; never a bare percentage, and '–' when nothing was measured."""
    if not r or not r.get("of"):
        return "–"
    return f"{r['n']}/{r['of']} ({100 * r['rate']:.0f}%)"


def eval_comparison_rows(analyses: list[dict]) -> list[dict]:
    rows = []
    for a in analyses:
        m, u, c = a["metrics"], a["usage"], a["config"]
        rows.append(
            {
                "Run": a["label"],
                "Pipeline": c["pipeline"],
                "Top-k": c["top_k"],
                "Questions": m["questions"],
                "References": a["references"]["status"].replace("_", " "),
                "Status match": fraction(m["status_match"]),
                "Required sources in context": fraction(m["required_sources_in_context"]),
                "Answers with verified citations": fraction(m["answers_citations_verified"]),
                "Citations structurally valid": fraction(m["citations_structurally_valid"]),
                "Model calls": u["logical_invocations"],
                "Input tokens": u["input_tokens"],
                "Output tokens": u["output_tokens"],
                "Est. cost (recorded)": f"${u['est_cost_usd']:.6f}",
                "Mean latency ms": m["latency_ms"]["mean"],
            }
        )
    return rows


def _stated(totals: dict | None) -> str:
    """Set-level totals a review stated without per-question grades (never turned into annotations)."""
    return "" if not totals else f"{totals['correct']}/{totals['of']} correct (stated; {totals['basis']})"


def quality_rows(analyses: list[dict], kinds: tuple[str, ...]) -> list[dict]:
    """Annotation-based answer quality, one row per run and evaluator, only for the given evaluator types."""
    return [
        {
            "Run": a["label"],
            "Evaluator": s["evaluator"]["id"],
            "Type": kind,
            "Rubric": s["evaluator"]["rubric_version"],
            "Correct": fraction(s["correct"]),
            "Correct or partial": fraction(s["correct_or_partial"]),
            "Appropriate abstentions": fraction(s["appropriate_abstentions"]),
            "Ungraded runs": s["ungraded"],
            "Stated totals": _stated(s.get("stated_totals")),
            "Identity": s["identity"].replace("_", " "),
        }
        for a in analyses
        for kind in kinds
        for s in a["annotations"].get(kind, [])
    ]


def provenance_rows(reports: dict[str, dict]) -> list[dict]:
    return [
        {"Report": name}
        | {k.replace("_", " ").capitalize(): "" if v is None else str(v) for k, v in describe(r).items()}
        for name, r in reports.items()
    ]


def category_rows(analysis: dict) -> list[dict]:
    return [
        {
            "Category": cat,
            "Questions": m["questions"],
            "Status match": fraction(m["status_match"]),
            "Required sources in context": fraction(m["required_sources_in_context"]),
            "Answers with verified citations": fraction(m["answers_citations_verified"]),
        }
        for cat, m in analysis["by_category"].items()
    ]


def _detail_label(key: str) -> str:
    """Short label for a span attribute; recorded (replayed) usage is labelled apart from incurred usage."""
    return ("recorded_" if ".recorded_usage." in key else "") + key.split(".")[-1]


def timeline_rows(spans: list[dict], trace_id: str) -> list[dict]:
    keep = (
        "ledgerwizard.execution",
        "gen_ai.request.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "ledgerwizard.recorded_usage.input_tokens",
        "ledgerwizard.outcome",
        "ledgerwizard.search.status",
        "ledgerwizard.retrieval.transport",
        "ledgerwizard.retrieval.hits",
        "ledgerwizard.turn_status",
    )
    return [
        {
            "Span": "  " * r["depth"] + r["name"],
            "Start ms": r["start_ms"],
            "Duration ms": r["duration_ms"],
            "Status": r["status"],
            "Error": r["error_type"] or "",
            "Details": ", ".join(f"{_detail_label(k)}={r['attributes'][k]}" for k in keep if k in r["attributes"]),
        }
        for r in span_rows(spans, trace_id)
    ]


def render_evals() -> None:
    """Saved evaluation reports, annotations and local spans. Reads files only: it never runs a model or retrieval."""
    st.caption(
        "Read-only: saved evaluation reports, annotation files and local OpenTelemetry spans. Nothing here "
        "calls a model or runs retrieval. Small datasets: every figure shows its denominator, and no "
        "difference is claimed to be statistically significant."
    )
    base = default_out_dir()
    names = sorted(p.name for p in base.glob("*_rag_eval.json")) if base.is_dir() else []
    if not names:
        st.info(f"No saved evaluation reports in `{base}`. Run `uv run ledger-wizard-rag-eval run` (mock) first.")
    else:
        chosen = st.multiselect(
            "Saved evaluation reports", names, default=[n for n in names if "live" in n][:4], key="eval_reports"
        )
        regrade = st.checkbox(
            "Regrade reports whose references changed, under the current dataset (labelled as "
            "regraded, not a reproduction)",
            value=False,
            key="eval_regrade",
        )
        problems: list[str] = []
        sets = load_annotation_dir(base / "annotations", problems)
        history, analyses, reports = GitHistory(), [], {}
        for n in chosen:  # one malformed file is reported and skipped; the others still render
            try:
                r = load_report(base / n)
                references = resolve_references(r, DATASET, regrade, history)
                analyses.append(
                    analyze_report(r, references, n.split("_rag_eval")[0], sets, n, report_fingerprint(base / n))
                )
                reports[n] = r
            except ReferenceMismatch as exc:
                st.warning(f"{n}: {exc}")
            except (OSError, ValueError, KeyError, TypeError) as exc:  # JSON errors are ValueErrors
                problems.append(f"{n}: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
        for problem in problems:
            st.warning(f"Could not read {problem} (skipped; the other files are shown).")
        for a in analyses:
            for rej in a["rejected_annotations"]:
                st.warning(
                    f"{a['label']}: annotations by {rej['evaluator']['id']} were not used: "
                    + "; ".join(rej["problems"])
                )
            for ex in a["references"]["excluded"]:
                st.caption(f"{a['label']}: {ex['id']} not graded ({ex['reason']}).")
        if analyses:
            st.markdown("**Configuration and provenance** (as recorded; reports before Checkpoint 13 have no manifest)")
            st.dataframe(provenance_rows(reports), hide_index=True)
            st.markdown(
                "**Deterministic metrics, calls, tokens, cost and latency** (recorded runs; status match is "
                "not answer accuracy; costs are estimates recorded with each run, not billing)"
            )
            st.dataframe(eval_comparison_rows(analyses), hide_index=True)
            st.markdown("**Answer quality: human annotations**")
            human = quality_rows(analyses, ("human",))
            if human:
                st.dataframe(human, hide_index=True)
            else:
                st.caption("No human annotations exist for these runs; human grading is still needed.")
            st.markdown(
                "**Answer quality: AI assistant reviews** (each assistant is its own evaluator; not human figures)"
            )
            others = quality_rows(analyses, ("assistant_review", "unspecified_reviewer"))
            if others:
                st.dataframe(others, hide_index=True)
            else:
                st.caption("No other reviews for these runs.")
            st.markdown("**LLM-judge verdicts** (automatic; not ground truth, never merged with the grades above)")
            judged = quality_rows(analyses, ("llm_judge",))
            if judged:
                st.dataframe(judged, hide_index=True)
            else:
                st.caption("No judge verdicts for these runs.")
            decision_problems: list[str] = []
            decisions = load_decision_dir(base / "decisions", decision_problems)
            for problem in decision_problems:
                st.warning(f"Could not read decision file {problem} (skipped).")
            if decisions:
                st.markdown("**Human workflow decisions** (approvals in the review workflow; not answer grading)")
                st.dataframe(
                    [
                        {
                            "Report": d.report,
                            "Question": d.question_id,
                            "Decision": d.decision,
                            "Submitted by": d.submitted_by,
                            "Basis": d.basis,
                        }
                        for d in decisions
                    ],
                    hide_index=True,
                )
            selected = st.selectbox("Inspect a run", [a["label"] for a in analyses], key="eval_inspect")
            detail = next(a for a in analyses if a["label"] == selected)
            st.dataframe(category_rows(detail), hide_index=True)
            if detail["failed_cases"]:
                st.markdown(f"**Cases to inspect** ({len(detail['failed_cases'])} of {detail['metrics']['questions']})")
                st.dataframe(
                    [
                        {
                            "Question": f["id"],
                            "Reasons": ", ".join(f["reasons"]),
                            "Status": f["status"],
                            "Citations": f["citation_state"],
                            "Answer or error": f["answer"],
                        }
                        for f in detail["failed_cases"]
                    ],
                    hide_index=True,
                )
            else:
                st.caption("No deterministic failure signals in this run (it may still contain factual errors).")
    st.divider()
    render_spans()


def render_spans() -> None:
    folder = default_telemetry_dir()
    files = sorted(folder.glob("*.jsonl"), reverse=True) if folder.is_dir() else []
    if not files:
        st.info(f"No saved spans in `{folder}`. Run `uv run ledger-wizard-observe demo` (offline) to create some.")
        return
    file = st.selectbox(
        "Saved spans (local OpenTelemetry export)", files, format_func=lambda f: f.name, key="spans_file"
    )
    span_problems: list[str] = []
    spans = load_spans(file, span_problems)
    for problem in span_problems:
        st.warning(f"Skipped a malformed span record: {problem}.")
    found = traces(spans)
    if not found:
        st.caption("This file holds no complete trace.")
        return
    chosen = st.selectbox(
        "Trace",
        found,
        format_func=lambda t: f"{t['name']} · {t['spans']} spans · {t['duration_ms']} ms",
        key="spans_trace",
    )
    st.dataframe(timeline_rows(spans, chosen["trace_id"]), hide_index=True)
    phases = review_phases(spans)
    if phases:
        st.markdown("**Stateful runs: original execution vs human review** (waiting time is not inference time)")
        st.dataframe(
            [
                {
                    "Conversation": p["conversation"][:8],
                    "Decision": p["decision"],
                    "Original execution ms": p["original_execution_ms"],
                    "Original generation ms": p["original_generation_ms"],
                    "Human waiting ms": p["human_waiting_ms"],
                    "Review execution ms": p["review_execution_ms"],
                    "Linked to turn": p["linked_to_turn"],
                }
                for p in phases
            ],
            hide_index=True,
        )
