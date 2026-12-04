"""LedgerWizard Streamlit demo. Presentation only: accounting runs through ``ledger_wizard.workflow``, question
answering through the ``ledger_wizard.rag`` pipelines; this module renders their results and decides nothing.

Structure: pure row builders (tables as lists of dicts) + small render functions + main().
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path

import streamlit as st

from ledger_wizard.accounting.ledger import LedgerAccount, TrialBalance
from ledger_wizard.accounting.statements import BalanceSheet, BankReconciliation, ProfitAndLoss
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.config import Settings
from ledger_wizard.domain import AccountingContext, EntryAssessment, JournalEntry
from ledger_wizard.ingestion import Scenario, list_scenarios, load_scenario
from ledger_wizard.mcp_retrieval.client import McpRetrieval, expected_config, server_parameters
from ledger_wizard.mcp_retrieval.server import missing_models
from ledger_wizard.observability import default_dir as default_telemetry_dir
from ledger_wizard.observability import review_phases, span_rows, traces
from ledger_wizard.rag.agentic import AgentConfig, AgenticResult, SearchRecord, ask_agentic
from ledger_wizard.rag.context import DEFAULT_CONTEXT_BUDGET
from ledger_wizard.rag.conversation import (
    DRAWING,
    MEMORY_CHARS,
    MEMORY_TURNS,
    ConversationError,
    ThreadConfig,
    ThreadInfo,
    ThreadTurn,
    ask_in_thread,
    decide_review,
    default_db_path,
    delete_thread,
    list_threads,
    new_thread_id,
    open_store,
)
from ledger_wizard.rag.evals.analysis import analyze_report, describe, load_report
from ledger_wizard.rag.evals.annotations import load_annotation_dir, load_decision_dir, report_fingerprint
from ledger_wizard.rag.evals.dataset import DATASET, GitHistory, ReferenceMismatch, resolve_references
from ledger_wizard.rag.evaluation import default_out_dir
from ledger_wizard.rag.langgraph_agentic import LangGraphResult, ask_langgraph, graph_dot, graph_mermaid
from ledger_wizard.rag.multi_agent import WORKFLOW, MultiAgentResult, ask_multi_agent, workflow_mermaid
from ledger_wizard.rag.multi_agent_demos import DEMOS
from ledger_wizard.rag.pipeline import DEFAULT_TOP_K, Generation, RagResult, ask
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.cli import DEFAULT_QDRANT_URL, connect
from ledger_wizard.retrieval.embedding import BgeEmbedder, default_cache_dir, is_model_cached
from ledger_wizard.retrieval.examples import ExampleQuery, examples_for, expected_rank
from ledger_wizard.retrieval.rerank import RERANK_DOWNLOAD_MB, RERANK_MODEL, CrossEncoderReranker, is_reranker_cached
from ledger_wizard.retrieval.search import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    MODES,
    Mode,
    RetrievalResult,
    retrieve,
)
from ledger_wizard.retrieval.store import COLLECTION, MAX_TOP_K, index_scenario, index_status
from ledger_wizard.telemetry import load_spans
from ledger_wizard.traces import default_trace_dir, list_traces
from ledger_wizard.workflow import RunResult, replay_trace, run_scenario

STATUS_COLOR = {"validated": "green", "needs_review": "orange", "rejected": "red"}
SEVERITY_COLOR = {"error": "red", "review": "orange", "warning": "gray"}
LEDGER_BANNER = {  # status -> (streamlit element name, text)
    "complete": (
        "success",
        "COMPLETE — all proposed entries passed deterministic checks and the bank reconciles. "
        "This does not guarantee that the model found every economic event in the documents.",
    ),
    "partial": (
        "warning",
        "PARTIAL — some entries are excluded, issues are open, or the bank does not reconcile. Statements are incomplete.",
    ),
    "incomplete": (
        "error",
        "INCOMPLETE — the agent run did not finish successfully. Statements cover only validated entries.",
    ),
    "unavailable": ("error", "UNAVAILABLE — no proposal was produced; no statements can be calculated."),
}


# ------------------------------------------------------------------ pure helpers


def fmt(x: Decimal | None) -> str:
    return "—" if x is None else f"{x:,.2f}"


def badge(status: str) -> str:
    return f":{STATUS_COLOR.get(status, 'gray')}[**{status}**]"


def amount_or_blank(x: Decimal) -> str:
    return fmt(x) if x else ""


def opening_rows(ctx: AccountingContext) -> list[dict]:
    return [{"Account": f"{k} {ctx.account(k).name}", "Balance": fmt(v)} for k, v in ctx.opening_balances.items()]


def entry_line_rows(entry: JournalEntry, ctx: AccountingContext) -> list[dict]:
    rows = []
    for ln in entry.lines:
        acc = ctx.account(ln.account)
        rows.append(
            {
                "Account": f"{ln.account} {acc.name if acc else '(unknown)'}",
                "Debit": fmt(ln.amount) if ln.side == "debit" else "",
                "Credit": fmt(ln.amount) if ln.side == "credit" else "",
                "Counterparty": ln.counterparty or "",
            }
        )
    return rows


def evidence_lines(entry: JournalEntry, assessment: EntryAssessment) -> list[str]:
    found = {(r.doc_id, r.quote) for r in assessment.evidence}
    return [
        f"{'✅' if (ev.doc_id, ev.quote) in found else '❌'} **{ev.doc_id}**: “{ev.quote}”" for ev in entry.evidence
    ]


def recon_rows(recs: list[BankReconciliation]) -> list[dict]:
    return [
        {
            "Account": r.account,
            "Date": str(r.date),
            "Bank statement (source document)": fmt(r.statement_balance),
            "Provisional ledger": fmt(r.ledger_balance),
            "Unreconciled difference": fmt(r.difference),
            "Status": r.status,
            "Note": r.note,
        }
        for r in recs
    ]


def pnl_rows(pnl: ProfitAndLoss, currency: str) -> list[dict]:
    """Profit and loss rows; the amount column is headed with the scenario's reporting currency."""
    rows = [{"Line": f"{x.code} {x.name}", currency: fmt(x.amount)} for x in pnl.revenue]
    rows.append({"Line": "Total revenue", currency: fmt(pnl.total_revenue)})
    rows += [{"Line": f"{x.code} {x.name}", currency: fmt(-x.amount)} for x in pnl.expenses]
    rows.append({"Line": "Total expenses", currency: fmt(-pnl.total_expenses)})
    rows.append({"Line": "Net income", currency: fmt(pnl.net_income)})
    return rows


def tb_rows(tb: TrialBalance) -> list[dict]:
    rows = [
        {"Account": f"{r.code} {r.name}", "Debit": amount_or_blank(r.debit), "Credit": amount_or_blank(r.credit)}
        for r in tb.rows
    ]
    rows.append({"Account": "Total", "Debit": fmt(tb.total_debit), "Credit": fmt(tb.total_credit)})
    return rows


def bs_rows(bs: BalanceSheet, currency: str) -> list[dict]:
    """Balance sheet rows; the amount column is headed with the scenario's reporting currency."""
    rows = [{"Line": f"{x.code} {x.name}", currency: fmt(x.amount)} for x in bs.assets]
    rows.append({"Line": "Total assets", currency: fmt(bs.total_assets)})
    rows += [{"Line": f"{x.code} {x.name}", currency: fmt(x.amount)} for x in bs.liabilities]
    rows.append({"Line": "Total liabilities", currency: fmt(bs.total_liabilities)})
    rows += [{"Line": f"{x.code} {x.name}".strip(), currency: fmt(x.amount)} for x in bs.equity]
    rows.append({"Line": "Total equity", currency: fmt(bs.total_equity)})
    return rows


MODE_LABELS: dict[str, Mode] = {"Dense": "dense", "BM25": "bm25", "Hybrid": "hybrid"}


def score_label(mode: Mode, reranked: bool) -> str:
    """What the final score means (scales differ between methods; none is a probability)."""
    if reranked:
        return "cross-encoder logit (orders passages for this query; not a probability)"
    return {
        "dense": "cosine similarity (−1…1)",
        "bm25": "BM25 score (unbounded, depends on the scenario's chunks)",
        "hybrid": "RRF score = Σ 1 / (k + rank) over dense and BM25",
    }[mode]


def empty_results_message(mode: Mode, doc_type: str | None) -> str:
    """Why a search returned nothing, for the selected method and filter."""
    where = f"among `{doc_type}` documents" if doc_type else "in this scenario"
    if mode == "bm25":
        return f"No results: BM25 found no chunk {where} that shares a search term with the query."
    # dense (and therefore hybrid) search always ranks every chunk that passes the filter
    return f"No results: there is no indexed chunk {where}."


def _num(x: float | None, digits: int) -> float | None:
    """Rounded number, or None (an empty cell) so the column stays numeric for Streamlit's Arrow tables."""
    return None if x is None else round(x, digits)


def ranked_rows(result: RetrievalResult) -> list[dict]:
    """One row per final result, with every component score and rank that applies (None = not found by it)."""
    rows = []
    for h in result.hits:
        row = {
            "Rank": h.rank,
            "Document": h.hit.doc_id,
            "Type": h.hit.doc_type or "",
            "Chunk": h.hit.chunk_index,
            "Chars": f"{h.hit.char_start}–{h.hit.char_end}",
            "Score": round(h.score, 4),
        }
        if result.mode != "bm25":
            row |= {"Dense rank": h.dense_rank, "Cosine": _num(h.dense_score, 4)}
        if result.mode != "dense":
            row |= {"BM25 rank": h.bm25_rank, "BM25": _num(h.bm25_score, 3)}
        if result.mode == "hybrid":
            row["RRF"] = _num(h.rrf_score, 4)
        if result.reranked:
            row["Rerank logit"] = _num(h.rerank_score, 3)
        row["Text"] = " ".join(h.hit.text.split())[:100]
        rows.append(row)
    return rows


def comparison_rows(results: list[RetrievalResult], expected_doc_id: str | None) -> list[dict]:
    """One row per retrieval configuration for the same query."""
    rows = []
    for r in results:
        docs = [h.hit.doc_id for h in r.hits]
        row = {
            "Method": next(k for k, v in MODE_LABELS.items() if v == r.mode),
            "Rerank": "yes" if r.reranked else "no",
            "Results (best first)": " › ".join(docs) or "(none)",
        }
        if expected_doc_id:
            row[f"Rank of {expected_doc_id}"] = expected_rank(expected_doc_id, docs)  # None = not in the top-k
        t = r.timings_ms
        row |= {
            "Retrieval ms": round(t["retrieval"], 1),
            "Rerank ms": round(t.get("rerank", 0.0), 1),
            "Total ms": round(t["total"], 1),
        }
        rows.append(row)
    return rows


def ledger_rows(acc: LedgerAccount) -> list[dict]:
    return [
        {
            "Date": str(r.date),
            "Entry": r.entry_id,
            "Description": r.description,
            "Debit": amount_or_blank(r.debit),
            "Credit": amount_or_blank(r.credit),
            "Balance": fmt(r.balance),
        }
        for r in acc.rows
    ]


# ------------------------------------------------------------------ render functions


def render_sidebar(
    settings: Settings, names: list[str], scenarios: dict[str, Scenario]
) -> tuple[str, bool, Path | None]:
    """Returns (scenario name, run clicked, trace to replay or None)."""
    with st.sidebar:
        st.title("📒 LedgerWizard")
        st.caption(
            "AI agent that proposes evidence-grounded journal entries; deterministic Python validates and posts them."
        )
        name = st.radio("Scenario", names, format_func=lambda n: scenarios[n].title)
        # Live mode: one confirmation authorizes exactly one run of this scenario (the key changes after each run
        # and with the scenario, so an earlier confirmation never carries over). Mock runs and replays need none.
        allowed = settings.mode != "live" or st.checkbox(
            f"I authorize one live run of this scenario (real API calls to `{settings.model}`; costs apply)",
            value=False,
            key=consent_key(f"accounting_live_{name}"),
        )
        run_clicked = st.button("▶ Run agent", type="primary", width="stretch", disabled=not allowed) and allowed
        replay_path = None
        traces = list_traces(default_trace_dir(), name)
        if traces:
            chosen = st.selectbox("Recorded trace", traces, format_func=lambda p: p.name)
            if st.button("🔁 Replay trace (no API call)", width="stretch"):
                replay_path = chosen
        else:
            st.caption("No recorded traces for this scenario (live runs are recorded).")
        st.divider()
        st.markdown(f"**Mode:** `{settings.mode}`  \n**Model:** `{settings.model}`")
        st.caption(
            f"max_tokens {settings.max_tokens} · iterations ≤ {settings.max_iterations} · "
            f"submit retries ≤ {settings.max_submit_retries} · token budget {settings.token_budget:,} · "
            f"thinking {settings.thinking} · effort {settings.effort}"
        )
    return name, run_clicked, replay_path


CONSENT_NONCE = "consent_nonce"


def consent_key(base: str) -> str:
    """Widget key of a one-use live-call confirmation (changes after each authorized run)."""
    return f"{base}_{st.session_state.get(CONSENT_NONCE, 0)}"


def spend_consent() -> None:
    st.session_state[CONSENT_NONCE] = st.session_state.get(CONSENT_NONCE, 0) + 1


def render_mode_banner(settings: Settings) -> None:
    if settings.mode == "mock":
        st.info(
            "**MOCK MODE** — model responses and token usage are **scripted**, not produced by Claude. "
            "Tool execution, validation, ledger and statements run for real.",
            icon="🧪",
        )
    else:
        st.error("**LIVE MODE** — real Claude API calls; costs apply.", icon="⚡")


def render_inputs(scenario: Scenario) -> None:
    ctx = scenario.context
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Source documents")
        for d in scenario.documents:
            with st.expander(f"**{d.doc_id}** · {d.doc_type} · {d.title}"):
                st.code(d.text, language=None)
    with right:
        st.subheader("Accounting context")
        st.markdown(f"**{ctx.company}** · {ctx.currency} · period {ctx.period_start} → {ctx.period_end}")
        st.markdown("**Opening balances** (debit +, credit −)")
        st.dataframe(opening_rows(ctx), hide_index=True)
        with st.expander("Chart of accounts"):
            st.dataframe(
                [
                    {"Code": a.code, "Name": a.name, "Type": a.type.value, "Class": a.account_class}
                    for a in ctx.accounts
                ],
                hide_index=True,
            )
        with st.expander("Posting rules"):
            st.dataframe(
                [
                    {"Event type": k, "Kind": r.kind, "Debit": ", ".join(r.debit), "Credit": ", ".join(r.credit)}
                    for k, r in ctx.posting_rules.items()
                ],
                hide_index=True,
            )
        with st.expander("Policies"):
            st.markdown("\n".join(f"- {p}" for p in ctx.policies))


def render_run(run: AgentRun) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Termination", run.termination)
    c2.metric("API calls", run.api_calls)
    c3.metric("Rejected submits", run.submit_rejections)
    c1, c2, c3 = st.columns(3)
    c1.metric("Input tokens", f"{run.input_tokens:,}")
    c2.metric("Output tokens", f"{run.output_tokens:,}")
    c3.metric("Est. cost (USD)", f"{run.est_cost_usd:.4f}")
    if run.mode == "mock":
        st.caption("Scripted mock run: token counts and cost are illustrative, not measured.")
    elif run.mode == "replay":
        st.caption("Replay: token counts and cost are those recorded in the original run; no API call was made.")
    latencies = ", ".join(f"{c.latency_ms:,.0f}" for c in run.model_calls) or "—"
    st.caption(
        f"Started {run.started_at or '—'} · duration {run.duration_ms:,.0f} ms · model call latency (ms): {latencies}"
    )
    if run.error:
        st.error(run.error)
    if run.model_text:
        with st.expander("Model's visible messages", expanded=True):
            for t in run.model_text:
                st.markdown(f"> {t}")
    st.subheader("Tool-call timeline")
    st.caption("Tool calls and results as exchanged with the model. Hidden model reasoning is not shown.")
    for i, call in enumerate(run.tool_calls, 1):
        mark = "❌" if call.is_error else "✅"
        with st.expander(f"{mark} #{i} · iteration {call.iteration} · `{call.name}`"):
            st.markdown("**Input**")
            st.json(call.input, expanded=call.name != "submit_proposal")
            st.markdown("**Result returned to the model**")
            st.code(call.output, language=None)


def render_trace_info(result: RunResult) -> None:
    if result.trace_path:
        st.caption(f"Trace recorded (outside Git): `{result.trace_path}`")
    rep = result.replay
    if rep is None:
        return
    st.info(
        f"**REPLAY** of `{Path(rep.trace).name}` — recorded {rep.recorded_at} ({rep.recorded_mode}, "
        f"`{rep.recorded_model}`). Recorded model responses were fed through the current tools, validation "
        "and accounting code; no API call was made.",
        icon="🔁",
    )
    if rep.compatibility:
        st.error(
            "**Diagnostic replay, not a reproduction** — inputs or configuration differ from the recording:\n"
            + "\n".join(f"- {c}" for c in rep.compatibility)
        )
    if rep.differences:
        st.error("Execution results differ from the recorded run:\n" + "\n".join(f"- {d}" for d in rep.differences))
    elif rep.compatibility:
        st.warning(
            "Execution results match the recording, but because the inputs differ this does not "
            "reproduce the recorded run."
        )
    else:
        st.success(
            "**Exact reproduction** — compatible inputs and identical execution results "
            "(same tool results and termination)."
        )
    if rep.final_result in ("different", "missing"):
        st.error(
            "The final financial result differs from the recorded snapshot:\n"
            + "\n".join(f"- {d}" for d in rep.final_result_differences)
        )
    st.caption(
        {
            "identical": "Final result: identical to the recorded snapshot (statements, balances, statuses).",
            "different": "Final result: differs from the recorded snapshot.",
            "unavailable": "Final result: not compared; this trace was recorded before final-result snapshots "
            "existed (it is never rebuilt from current code).",
            "missing": "Final result: the snapshot this trace format requires is missing.",
        }[rep.final_result]
        + (f" Provenance: {rep.provenance['status'].replace('_', ' ')}." if rep.provenance else "")
    )


def render_entry(entry: JournalEntry, assessment: EntryAssessment, ctx: AccountingContext) -> None:
    with st.container(border=True):
        st.markdown(
            f"**{entry.entry_id}** · {entry.date} · `{entry.event_type}` · {entry.description} — "
            f"{badge(assessment.status.value)} · confidence *{entry.confidence}*"
        )
        st.dataframe(entry_line_rows(entry, ctx), hide_index=True)
        for line in evidence_lines(entry, assessment):
            st.markdown(line)
        st.caption(
            f"Refs: document `{entry.document_ref}` · payment `{entry.payment_ref or '—'}` · {entry.explanation}"
        )
        for f in assessment.findings:
            st.markdown(f"- :{SEVERITY_COLOR[f.severity.value]}[{f.severity.value}] `{f.category}` {f.message}")


def render_entries(result: RunResult, ctx: AccountingContext) -> None:
    proposal = result.run.proposal
    if proposal is None:
        st.warning("No proposal was produced.")
        return
    st.caption(
        "Statuses are computed by deterministic validation only (**validated** = passed checks, not "
        "'correct'). The model cannot set them. Human approval is not implemented in this MVP."
    )
    assessments = {a.entry_id: a for a in result.report.assessments}
    for e in proposal.entries:
        render_entry(e, assessments[e.entry_id], ctx)
    st.subheader("Issues raised by the agent")
    if proposal.issues:
        for issue in proposal.issues:
            st.warning(
                f"**{issue.kind}** — {issue.description}  \n"
                f"Documents: {', '.join(issue.doc_ids) or '—'} · Entries: {', '.join(issue.entry_ids) or '—'}"
            )
    else:
        st.caption("None.")
    for f in result.report.general:
        st.caption(f"{f.severity.value}: {f.message}")


def render_statements(result: RunResult, currency: str) -> None:
    kind, text = LEDGER_BANNER[result.ledger_status]
    getattr(st, kind)(f"**PROVISIONAL** ledger status: {text}")
    for note in result.notes:
        st.markdown(f"- {note}")
    if result.unreferenced_documents:
        st.info(
            "Not referenced by any entry, issue or bank balance (informational — may be non-accounting "
            f"documents such as quotes or memos, or missed events): {', '.join(result.unreferenced_documents)}",
            icon="ℹ️",
        )
    if result.balance_sheet is None:
        return
    if result.excluded:
        st.markdown(
            "**Excluded from provisional ledger:** "
            + ", ".join(f"{k} ({badge(v)})" for k, v in result.excluded.items())
        )

    st.subheader("Bank reconciliation")
    if result.bank_reconciliation:
        st.dataframe(recon_rows(result.bank_reconciliation), hide_index=True)
    else:
        st.caption("Not available: no bank statement in the documents.")

    left, right = st.columns(2)
    with left:
        st.subheader("Profit and loss (provisional)")
        st.dataframe(pnl_rows(result.profit_and_loss, currency), hide_index=True)
        st.subheader("Trial balance (provisional)")
        st.dataframe(tb_rows(result.trial_balance), hide_index=True)
        st.caption("Balanced ✅" if result.trial_balance.balanced else "NOT balanced ❌")
    with right:
        st.subheader("Balance sheet (provisional)")
        st.dataframe(bs_rows(result.balance_sheet, currency), hide_index=True)
        st.caption("Assets = Liabilities + Equity ✅" if result.balance_sheet.balanced else "Does NOT balance ❌")

    with st.expander("General ledger (provisional)"):
        for acc in result.general_ledger:
            st.markdown(f"**{acc.code} {acc.name}** — opening {fmt(acc.opening)}, closing {fmt(acc.closing)}")
            if acc.rows:
                st.dataframe(ledger_rows(acc), hide_index=True)


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder() -> BgeEmbedder:
    """One model instance for all reruns and sessions; loaded on first explicit use only."""
    return BgeEmbedder()


@st.cache_resource(show_spinner="Loading reranking model…")
def get_reranker() -> CrossEncoderReranker:
    """Loaded on the first search that asks for reranking; never at startup."""
    return CrossEncoderReranker()


@st.cache_resource(show_spinner=False)
def get_qdrant():
    return connect()


def qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)


RESULTS_KEY = "semantic_results"
COMPARE_KEY = "semantic_comparison"


def rank_check(
    example: ExampleQuery | None, scenario: Scenario, query: str, doc_type: str | None, doc_ids: list[str]
) -> tuple[bool, int | None]:
    """(applicable, rank of the expected document). Applicable only for the unedited example query and a
    document-type filter that does not exclude the expected document."""
    if example is None or query.strip() != example.query:
        return False, None
    expected_type = next((d.doc_type for d in scenario.documents if d.doc_id == example.expected_doc_id), None)
    if doc_type is not None and doc_type != expected_type:
        return False, None
    return True, expected_rank(example.expected_doc_id, doc_ids)


def _index_status(client, scenario: Scenario, chunking: ChunkingConfig):
    try:
        return index_status(client, BgeEmbedder, scenario, chunking)
    except Exception as exc:
        st.error(f"Could not read the index status: {type(exc).__name__}: {exc}")
        return None


def _request_problem(params: dict, status) -> str:
    if not params["query"]:
        return "Enter a query."
    if status.state != "indexed":
        return "Index (or reindex) this scenario first."
    if params["candidates"] < params["top_k"]:
        return "Candidate depth must be at least the final top-k."
    return ""


def _stored(key: str, params: dict, status, button: str):
    """Results stored for exactly these parameters and a current index, else None."""
    stored = st.session_state.get(key)
    if not stored or stored["scenario"] != params["scenario"]:
        return None  # never show another scenario's results
    if any(stored[k] != v for k, v in params.items()) or status.state != "indexed":
        st.caption(f"The search parameters or the index changed since the last run; press {button} to update.")
        return None
    return stored


def _render_result(
    result: RetrievalResult,
    example: ExampleQuery | None,
    scenario: Scenario,
    query: str,
    doc_type: str | None,
    top_k: int,
) -> None:
    t = result.timings_ms
    parts = [f"{name} {t[key]:.0f} ms" for key, name in (("dense", "dense"), ("bm25", "BM25")) if key in t]
    rerank = f"reranking {t['rerank']:.0f} ms" if "rerank" in t else "no reranking"
    st.caption(
        f"{len(result.hits)} result(s) from {result.candidates} candidate(s) · retrieval {t['retrieval']:.0f} ms "
        f"({', '.join(parts)}) · {rerank} · total {t['total']:.0f} ms (time inside the search call; model "
        f"loading is not included). Score = {score_label(result.mode, result.reranked)}."
    )
    for note in result.notes:
        st.info(note)
    applicable, rank = rank_check(example, scenario, query, doc_type, [h.hit.doc_id for h in result.hits])
    if applicable:
        verdict = f"rank {rank}" if rank else f"not in the top {top_k}"
        (st.success if rank == 1 else st.warning)(f"Expected {example.expected_doc_id}: {verdict}.")
    elif example:
        st.caption("Expected-document check not applicable (query edited or filtered out by the document type).")
    if not result.hits:
        st.info(empty_results_message(result.mode, doc_type))
        return
    st.dataframe(ranked_rows(result), hide_index=True)
    for h in result.hits:
        with st.expander(
            f"#{h.rank} · {h.score:.4f} · {h.hit.doc_id} · chunk {h.hit.chunk_index} · "
            f"chars {h.hit.char_start}–{h.hit.char_end}"
        ):
            st.code(h.hit.text, language=None)
            st.json(
                {
                    "scenario_id": h.hit.scenario_id,
                    "doc_id": h.hit.doc_id,
                    "doc_type": h.hit.doc_type,
                    "chunk_id": h.hit.chunk_id,
                    "chunk_index": h.hit.chunk_index,
                    "char_start": h.hit.char_start,
                    "char_end": h.hit.char_end,
                    "token_count": h.hit.token_count,
                    "final_score": h.score,
                    "dense_rank": h.dense_rank,
                    "cosine_similarity": h.dense_score,
                    "bm25_rank": h.bm25_rank,
                    "bm25_score": h.bm25_score,
                    "rrf_score": h.rrf_score,
                    "rerank_logit": h.rerank_score,
                }
            )


def render_semantic_search(scenario: Scenario) -> None:
    chunking = ChunkingConfig()
    st.caption(
        "Standalone retrieval (no answer generation, i.e. not RAG). Dense: BGE embeddings in a local Qdrant "
        "server. BM25: lexical scoring of the same indexed chunks. Hybrid: Reciprocal Rank Fusion of both. "
        "Optional cross-encoder reranking. Score scales differ between methods; none is a probability."
    )
    st.markdown(
        f"**Model** `{BgeEmbedder.model_name}` · **Dimensions** {BgeEmbedder.dim} · "
        f"**Chunks** {chunking.chunk_size} tokens, overlap {chunking.overlap} · **Collection** `{COLLECTION}`  \n"
        f"**Reranker** `{RERANK_MODEL}` (optional) · "
        f"**Qdrant** `{qdrant_url()}` · [Open Qdrant Dashboard]({qdrant_url()}/dashboard)"
    )

    try:
        client = get_qdrant()
        client.get_collections()
    except Exception as exc:
        st.error(
            f"Qdrant is not reachable at {qdrant_url()} ({type(exc).__name__}). Start the server as described "
            "in docs/VECTOR_SEARCH_SETUP.md, then reload this page."
        )
        return
    status = _index_status(client, scenario, chunking)
    if status is None:
        return
    if status.state == "incompatible":
        st.error(f"Index configuration mismatch: {status.detail}. Nothing was changed; resolve it before indexing.")
        return
    if status.state == "indexed":
        st.success(f"Connected · {status.chunks} chunks indexed for `{scenario.name}` (up to date).")
    elif status.state == "stale":
        st.warning(f"Index for `{scenario.name}` is out of date ({status.detail}). Reindex before searching.")
    else:
        st.warning(f"Connected · `{scenario.name}` is not indexed yet ({status.detail or 'no chunks'}).")

    cached = is_model_cached()
    allow_download = cached or st.checkbox(
        f"Allow one-time model download (~65 MB) into {default_cache_dir()}", value=False
    )
    if not cached:
        st.info("The embedding model is not in the local cache. Indexing and dense/hybrid search need it.")

    if st.button(f"Index / reindex `{scenario.name}`", disabled=not allow_download):
        try:
            report = index_scenario(client, get_embedder(), scenario, chunking)
        except Exception as exc:
            st.error(f"Indexing failed: {type(exc).__name__}: {exc}")
        else:
            st.success(
                f"Indexed {report.documents} documents → {report.chunks} chunks in {report.seconds:.2f} s "
                f"(points {report.points_before} → {report.points_after})."
            )
            for key in (RESULTS_KEY, COMPARE_KEY):  # results from the previous index are no longer valid
                st.session_state.pop(key, None)
            status = _index_status(client, scenario, chunking)
            if status is None:
                return

    examples = examples_for(scenario.name)
    labels = ["(custom query)"] + [e.query for e in examples]
    choice = st.selectbox("Example query", labels, key=f"example_{scenario.name}")
    example = next((e for e in examples if e.query == choice), None)
    query = st.text_input("Query", value=example.query if example else "", key=f"query_{scenario.name}_{choice}")
    mode = MODE_LABELS[st.radio("Retrieval method", list(MODE_LABELS), horizontal=True, key=f"mode_{scenario.name}")]
    rerank = st.checkbox("Rerank the candidates with the cross-encoder", key=f"rerank_{scenario.name}")
    c1, c2, c3, c4 = st.columns(4)
    top_k = int(c1.number_input("Final top-k", min_value=1, max_value=20, value=5, step=1))
    candidates = int(
        c2.number_input("Candidate depth", min_value=1, max_value=MAX_TOP_K, value=DEFAULT_CANDIDATES, step=1)
    )
    rrf_k = int(c3.number_input("RRF constant k (hybrid)", min_value=1, max_value=1000, value=DEFAULT_RRF_K, step=1))
    doc_types = sorted({d.doc_type for d in scenario.documents if d.doc_type})
    choice_type = c4.selectbox("Document type", ["(all)"] + doc_types)
    doc_type = None if choice_type == "(all)" else choice_type
    reranker_cached = is_reranker_cached()
    allow_rerank = reranker_cached or st.checkbox(
        f"Allow one-time reranker download (~{RERANK_DOWNLOAD_MB} MB) into {default_cache_dir()}", value=False
    )
    if example:
        st.caption(f"Expected source: **{example.expected_doc_id}**. {example.note}")
    compare_params = {
        "scenario": scenario.name,
        "query": query.strip(),
        "top_k": top_k,
        "candidates": candidates,
        "rrf_k": rrf_k,
        "doc_type": doc_type,
    }
    params = compare_params | {"mode": mode, "rerank": rerank}

    can_search = (allow_download or mode == "bm25") and (allow_rerank or not rerank)
    if st.button("Search", type="primary", disabled=not can_search):
        problem = _request_problem(params, status)
        if problem:
            st.warning(problem)
        else:
            try:
                result = retrieve(
                    client,
                    BgeEmbedder if mode == "bm25" else get_embedder(),
                    scenario,
                    query,
                    mode,
                    top_k,
                    candidates,
                    doc_type,
                    get_reranker() if rerank else None,
                    rrf_k,
                    chunking,
                )
            except Exception as exc:
                st.session_state.pop(RESULTS_KEY, None)
                st.error(f"Search failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state[RESULTS_KEY] = {**params, "result": result}

    if st.button("Compare all six configurations", disabled=not (allow_download and allow_rerank)):
        problem = _request_problem(compare_params, status)
        if problem:
            st.warning(problem)
        else:
            try:
                results = [
                    retrieve(
                        client,
                        get_embedder(),
                        scenario,
                        query,
                        m,
                        top_k,
                        candidates,
                        doc_type,
                        get_reranker() if r else None,
                        rrf_k,
                        chunking,
                    )
                    for m in MODES
                    for r in (False, True)
                ]
            except Exception as exc:
                st.session_state.pop(COMPARE_KEY, None)
                st.error(f"Comparison failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state[COMPARE_KEY] = {**compare_params, "results": results}

    stored = _stored(RESULTS_KEY, params, status, "Search")
    if stored:
        _render_result(stored["result"], example, scenario, query, doc_type, top_k)
    compared = _stored(COMPARE_KEY, compare_params, status, "Compare")
    if compared:
        applicable, _ = rank_check(example, scenario, query, doc_type, [])
        st.markdown("**Same query, all six configurations**")
        st.dataframe(
            comparison_rows(compared["results"], example.expected_doc_id if applicable else None), hide_index=True
        )
        st.caption(
            "Latencies cover retrieval and reranking inside each search call. Loading a model happens before "
            "the call and is not included; the first query after loading can still be slower (ONNX warm-up)."
        )


# ------------------------------------------------------------------ RAG tab

RAG_KEY = "rag_result"
GENERATION_LABELS: dict[str, Generation] = {
    "Mock (offline, extractive stand-in; no API call)": "mock",
    "Live (Claude; one API call, costs apply)": "live",
}
OUTCOME_LABEL = {
    "answered": "ANSWERED",
    "insufficient_evidence": "INSUFFICIENT EVIDENCE",
    "conflicting_evidence": "CONFLICTING EVIDENCE",
}
PIPELINE_LABELS = {
    "Standard RAG (fixed pipeline: one retrieval with the question, one model call)": "standard",
    "Agentic RAG (the model writes its own searches, then answers)": "agentic",
    "LangGraph Agentic RAG (the same agent as an explicit LangGraph graph with ChatAnthropic)": "langgraph",
    "Multi-agent review (opt-in, offline demonstration: researcher, reviewer and a deterministic supervisor)": "multi_agent",
}
BACKEND_LABELS = {
    "Local (in-process retrieval)": "local",
    "MCP server (stdio subprocess, same retrieval behind the Model Context Protocol)": "mcp",
}
MEMORY_LABELS = {"Stateless (default)": False, "Conversation thread (memory, checkpoints)": True}
NEW_THREAD = "➕ New conversation"
THREAD_KEY = "conversation_thread"  # scenario -> selected thread id
SHOWN_KEY = "conversation_shown"  # thread id -> what the user was shown: checkpoint and pending review (if any)
ATTEMPT_KEY = "conversation_attempt"  # the last question refused before it ran (nothing recorded)
TURN_BANNER = {  # latest persisted status -> (streamlit element name, text)
    "paused": ("warning", "Awaiting human review: the candidate below is not published and not in memory."),
    "approved": ("success", "Published after review (an answered question is also added to memory)."),
    "completed": ("success", "Published without review (an answered question is also added to memory)."),
    "rejected": ("error", "Rejected by the reviewer: withheld, not published, not in memory."),
    "failed": (
        "error",
        "Not publishable (failed generation, limit, retrieval or citation checks): nothing was "
        "published or remembered.",
    ),
    "interrupted": (
        "warning",
        "The last turn did not finish (for example, the checkpoint store failed); start a new conversation.",
    ),
}
AGENT = AgentConfig()  # app-side limits for Agentic RAG (the context budget comes from the input below)
AGENTIC_GENERATION_LABELS: dict[str, Generation] = {
    "Mock (offline, scripted stand-in: two searches, then an extractive answer; no API call)": "mock",
    f"Live (Claude; up to {AGENT.max_llm_calls} API calls, costs apply)": "live",
}
TERMINATION_LABEL = {
    "submitted": "the model submitted an answer",
    "max_llm_calls": "model call limit reached",
    "token_budget": "API token budget reached",
    "max_tokens": "a response was cut off at max_tokens",
    "no_tool_call": "the model stopped without answering",
    "api_error": "API error",
    "retrieval_failed": "retrieval failed",
    "invalid_tool_call": "the model returned a malformed tool call",
}


def rag_context_rows(result: RagResult) -> list[dict]:
    """The retrieved chunks and what happened to each in context construction."""
    sources = {s.chunk_id: s for s in result.context.sources}
    skipped = {s.chunk_id: s for s in result.context.skipped}
    rows = []
    for h in result.retrieval.hits:
        s, k = sources.get(h.hit.chunk_id), skipped.get(h.hit.chunk_id)
        rows.append(
            {
                "Rank": h.rank,
                "Source": s.label if s else "",
                "Document": h.hit.doc_id,
                "Type": h.hit.doc_type or "",
                "Chars sent": f"{s.char_start}–{s.char_end}" if s else "",
                "In context": (f"yes (shares text with {', '.join(s.overlaps)})" if s.overlaps else "yes")
                if s
                else f"no ({k.reason})",
                "Est. tokens": s.estimated_tokens if s else (k.estimated_tokens or None),
                "Score": round(h.score, 4),
                "Dense rank": h.dense_rank,
                "BM25 rank": h.bm25_rank,
                "Rerank logit": _num(h.rerank_score, 3),
            }
        )
    return rows


def _render_rag_result(result: RagResult) -> None:
    st.markdown(f"**Question:** {result.question}")
    gen = result.generation
    st.caption(
        f"Retrieval: {result.mode}{' + rerank' if result.reranked else ''} · generation: "
        f"{f'{gen.mode} `{gen.model}`' if gen else 'not run'} · decided by: {result.decided_by}"
    )
    _render_answer(result)
    if gen and gen.mode == "mock":
        st.info(
            "Mock generation: a deterministic extractive stand-in that quotes the best-matching source line. "
            "It is not a language model; token counts and cost are 0."
        )
    _render_citations(result)

    if result.retrieval is not None:
        st.markdown("**Retrieved context**")
        st.dataframe(rag_context_rows(result), hide_index=True)
        ctx = result.context
        st.caption(
            f"Source text: {len(ctx.sources)} complete chunk(s), about {ctx.estimated_tokens} estimated "
            f"tokens of a {ctx.budget} estimated-token budget (rough estimate = characters / 3, not a token "
            "count or hard limit). A chunk that does not fit is left out whole; chunks are never shortened."
        )
    t = result.timings_ms
    if gen is None:
        tokens = "no model call"
    elif gen.mode == "mock":
        tokens = "mock generation: no API call, 0 tokens, $0"
    else:
        tokens = (
            f"{gen.input_tokens:,} in / {gen.output_tokens:,} out tokens (from the API response) · "
            f"est. cost ${gen.est_cost_usd:.6f}"
        )
    st.caption(
        f"Latency: retrieval {t.get('retrieval', 0):.0f} ms (includes the index compatibility and freshness "
        f"checks) · generation {t.get('generation', 0):.0f} ms · total {t.get('total', 0):.0f} ms · {tokens} · "
        f"estimated request size ≈ {result.prompt_estimated_tokens} (actual usage has been about 1.4–1.6× "
        "this estimate)."
    )


def _render_answer(result: RagResult) -> None:
    """The outcome banner and the answer, shared by Standard and Agentic RAG."""
    if result.outcome in ("retrieval_failed", "generation_failed", "limit_reached"):
        st.error(f"**{result.outcome.replace('_', ' ').upper()}** — {result.error}")
    else:
        label = OUTCOME_LABEL[result.outcome]
        if result.decided_by == "pipeline":
            st.warning(f"**{label}** (decided before generation; no model call) — {result.answer.answer}")
        elif result.citation_problems:
            st.error(
                f"**{label}, but the citations failed verification — do not rely on this answer.** "
                + " ".join(result.citation_problems)
            )
            st.markdown(f"> {result.answer.answer}")
        else:
            state = (
                "all submitted citations structurally verified"
                if result.citation_state == "verified"
                else "no citations (abstention)"
            )
            (st.success if result.outcome == "answered" else st.warning)(f"**{label}** · {state}")
            st.markdown(f"> {result.answer.answer}")


def _render_citations(result: RagResult) -> None:
    if result.citations:
        st.markdown("**Citations**")
        for c in result.citations:
            where = f"{c.doc_id} · chars {c.char_start}–{c.char_end}" if c.char_start is not None else (c.doc_id or "?")
            with st.expander(f"{'✅' if c.verified else '❌'} {where} · “{c.quote[:80]}”"):
                if c.problem:
                    st.error(c.problem)
                source = result.context.source(c.chunk_id)
                if source:
                    st.code(source.text, language=None)
                st.json({"chunk_id": c.chunk_id, "quote": c.quote, "verified": c.verified})
    if result.answer is not None and result.decided_by == "model":
        st.caption(
            "Citation verification is structural: the chunk was provided and the quote occurs at the stated "
            "offsets of the current document. It does not prove that every claim in the answer follows from "
            "the quotes."
        )


def search_rows(record: SearchRecord, result: AgenticResult) -> list[dict]:
    """The hits of one agentic search and what the model was shown of each."""
    rows = []
    for h in record.retrieval.hits:
        c = h.hit
        source = next(
            (
                s
                for s in result.context.sources + result.undelivered
                if s.doc_id == c.doc_id and s.char_start <= c.char_start and c.char_end <= s.char_end
            ),
            None,
        )
        if c.chunk_id in record.omitted_for_budget:
            shown = "not shown (evidence budget exhausted)"
        elif source.label in record.undelivered:
            shown = f"retrieved as {source.label}, never delivered (the run ended first)"
        elif source.label in record.delivered:
            shown = f"new excerpt {source.label}" + (
                f" (shares text with {', '.join(source.overlaps)})" if source.overlaps else ""
            )
        else:
            shown = f"already shown as {source.label}"
        rows.append(
            {
                "Rank": h.rank,
                "Document": c.doc_id,
                "Type": c.doc_type or "",
                "Chars": f"{c.char_start}–{c.char_end}",
                "Shown to the model": shown,
                "Excerpt": " ".join(c.text.split())[:120],
                "Score": round(h.score, 4),
            }
        )
    return rows


def evidence_rows(result: AgenticResult) -> list[dict]:
    """Every excerpt delivered to the model during the run (the citable evidence)."""
    first = {label: s.number for s in result.searches for label in s.delivered}
    return [
        {
            "Source": s.label,
            "From search": first.get(s.label),
            "Document": s.doc_id,
            "Type": s.doc_type or "",
            "Chars": f"{s.char_start}–{s.char_end}",
            "Est. tokens": s.estimated_tokens,
            "Shares text with": ", ".join(s.overlaps),
        }
        for s in result.context.sources
    ]


def graph_event_rows(result: LangGraphResult) -> list[dict]:
    return [{"Step": e["step"], "Graph node": e["node"], "What the node did": e["detail"]} for e in result.events]


def backend_call_rows(result: LangGraphResult) -> list[dict]:
    return [
        {
            "Call": i,
            "MCP tool": c["tool"],
            "Query": c["query"],
            "Filter": c["doc_type"] or "",
            "Status": c.get("status", ""),
            "Chunks returned": len(c.get("hits", [])),
            "ms": c.get("ms"),
        }
        for i, c in enumerate(result.backend_calls, 1)
    ]


def _render_graph(result: LangGraphResult, graph=None, executed: set[str] = frozenset()) -> None:
    """The graph and its events. ``graph`` = the stateful graph for conversation turns (``executed`` adds the
    recording, review and publication nodes known from the persisted status)."""
    st.markdown("**LangGraph execution**")
    st.caption(
        f"Retrieval backend: {result.retrieval_backend}. With MCP, every search below went to the stdio server "
        "as a search_documents tool call; evidence, budgets and citation checks stayed in this app."
    )
    if result.backend_calls:
        st.dataframe(backend_call_rows(result), hide_index=True)
    st.caption(
        "Graph-node execution events streamed by LangGraph: which node ran, in order, and what it did. They "
        "are not the model's reasoning, which is not available and not shown. Nodes that ran are shaded; "
        "dashed edges are conditional."
    )
    st.graphviz_chart(graph_dot({e["node"] for e in result.events} | set(executed), graph))
    st.dataframe(graph_event_rows(result), hide_index=True)
    with st.expander("Mermaid source of the graph (generated locally)"):
        st.code(graph_mermaid(graph), language=None)


def _render_agentic_result(result: AgenticResult) -> None:
    st.markdown(f"**Question:** {result.question}")
    gen, cfg = result.generation, result.config
    st.caption(
        f"Agentic RAG · each search: {result.mode}{' + rerank' if result.reranked else ''}, top-k "
        f"{cfg['top_k']} of {cfg['candidates']} candidates (fixed by the app) · generation: {gen.mode} "
        f"`{gen.model}` · stopped because: {TERMINATION_LABEL.get(result.termination, result.termination)}"
    )
    _render_answer(result)
    if gen.mode == "mock":
        st.info(
            "Mock generation: a deterministic scripted stand-in (it searches with the question, searches again "
            "with its keywords, then quotes the best-matching excerpt). It is not a language model; token counts "
            "and cost are 0."
        )
    _render_citations(result)

    st.markdown("**Search timeline**")
    st.caption(
        "Each search the model requested, in order, and what the tool returned. Only tool calls and tool "
        "results are shown; the model's hidden reasoning is not available and is not shown."
    )
    if not result.searches:
        st.caption("The model made no search.")
    for s in result.searches:
        title = (
            f"#{s.number} · model call {s.llm_call} · {s.status} · “{s.query[:80]}” · filter: {s.doc_type or 'none'}"
        )
        with st.expander(title):
            if s.repeat_of is not None:
                st.warning(
                    f"Repeated search: identical to #{s.repeat_of} (same query and filter); not retrieved again."
                )
            if s.note:
                st.caption(s.note)
            if s.retrieval is not None and s.retrieval.hits:
                st.dataframe(search_rows(s, result), hide_index=True)
    st.markdown("**Accumulated evidence shown to the model**")
    ctx = result.context
    if result.undelivered:
        st.warning(
            f"{len(result.undelivered)} retrieved excerpt(s) never reached the model because the run ended "
            f"before their tool results were sent ({', '.join(s.label for s in result.undelivered)}). "
            "They are not counted as delivered and cannot be cited."
        )
    if ctx.sources:
        st.dataframe(evidence_rows(result), hide_index=True)
    st.caption(
        f"{len(ctx.sources)} excerpt(s), about {ctx.estimated_tokens} of {ctx.budget} estimated tokens "
        "(characters / 3), cumulative over all searches. Excerpts are whole chunks, each shown once; a chunk "
        "that does not fit is not shown and cannot be cited. Citations are checked against this evidence only."
    )
    executed = sum(s.status in ("retrieved", "no_terms", "failed") for s in result.searches)
    tokens = (
        "mock: no API call, 0 tokens, $0"
        if gen.mode == "mock"
        else f"{gen.input_tokens:,} in / {gen.output_tokens:,} out tokens (from the API responses) · est. cost "
        f"${gen.est_cost_usd:.6f}"
    )
    t = result.timings_ms
    st.caption(
        f"Model calls {result.llm_calls}/{cfg['max_llm_calls']} · searches executed {executed}/"
        f"{cfg['max_searches']} ({len(result.searches)} requested) · tool calls {result.tool_calls} · {tokens} "
        f"(token budget {cfg['token_budget']:,}, checked before each call) · latency: retrieval "
        f"{t.get('retrieval', 0):.0f} ms · generation {t.get('generation', 0):.0f} ms · total "
        f"{t.get('total', 0):.0f} ms"
    )


def retrieval_models(backend: str, mode: str, rerank: bool) -> tuple:
    """(embedder, reranker) for this app process; with MCP nothing is loaded here (the server retrieves)."""
    if backend == "mcp":
        return None, (RERANK_MODEL if rerank else None)
    return (BgeEmbedder if mode == "bm25" else get_embedder()), (get_reranker() if rerank else None)


def thread_config(params: dict, chunking: ChunkingConfig) -> ThreadConfig:
    return ThreadConfig(
        mode=params["mode"],
        top_k=params["top_k"],
        candidates=params["candidates"],
        reranker=RERANK_MODEL if params["rerank"] else None,
        agent=dataclasses.replace(AGENT, context_budget=params["budget"]),
        generation=params["generation"],
        chunking=chunking,
    )


def thread_label(info: ThreadInfo) -> str:
    return f"{info.thread_id[:8]} · {info.status} · {info.turns} turn(s) · “{info.last_question[:50]}”"


def thread_settings(config: dict) -> str:
    """A thread's own retrieval and model settings, as the user would set them in the controls above."""
    r, m = config["retrieval"], config["model"]
    return (
        f"{r['mode']}{' + rerank' if r['reranker'] else ''}, top-k {r['top_k']} of {r['candidates']} candidates, "
        f"context budget {config['agent']['context_budget']}, generation {m['generation']} (`{m['model']}`)"
    )


def memory_rows(info: ThreadInfo) -> list[dict]:
    return [
        {"Turn": m["turn"], "Question": m["question"], "Published answer (context only, not evidence)": m["answer"]}
        for m in info.memory
    ]


def turn_log_rows(info: ThreadInfo) -> list[dict]:
    return [
        {
            "Turn": r["turn"],
            "Question": r["question"][:80],
            "Status": r["status"],
            "Outcome": r["outcome"],
            "Citations": r["citation_state"],
            "Reviewed": "yes" if r["reviewed"] else "no",
            "Reason": r["reason"],
        }
        for r in info.log
    ]


def review_rows(review: dict) -> list[dict]:
    """The deterministic citation checks of a pending candidate, with the excerpts each citation points to."""
    texts_ = {e["chunk_id"]: f"{e['label']} · {e['doc_id']}" for e in review["excerpts"]}
    return [
        {
            "Chunk": c["chunk_id"],
            "Source": texts_.get(c["chunk_id"], "not delivered"),
            "Quote": c["quote"],
            "Verified": "✅" if c["verified"] else "❌",
            "Problem": c["problem"],
        }
        for c in review["verdict"]["citations"]
    ]


def _render_review(info: ThreadInfo) -> tuple[str, str] | None:
    """The pending review: what the reviewer decides on. Returns (decision, reason) when a button was pressed."""
    review = info.review
    st.warning(
        f"**Pending review (turn {review['turn']})** — not published, not in memory. Deterministic checks "
        f"passed: outcome `{review['verdict']['outcome']}`, citations `{review['verdict']['citation_state']}`. "
        "Approving publishes this exact candidate; rejecting withholds it. Neither calls the model or retrieval."
    )
    st.markdown(
        f"**Question:** {review['question']}  \n**Candidate ({review['candidate']['status']}):** "
        f"{review['candidate']['answer']}"
    )
    st.caption(f"Produced with: {thread_settings(review['config'])}.")
    if review["verdict"]["citations"]:
        st.dataframe(review_rows(review), hide_index=True)
    with st.expander(f"Cited excerpts ({len(review['excerpts'])}) and search history ({len(review['searches'])})"):
        for e in review["excerpts"]:
            st.caption(f"{e['label']} · {e['doc_id']} · {e['chunk_id']}")
            st.code(e["text"], language=None)
        st.dataframe(
            [
                {
                    "#": s["number"],
                    "Query": s["query"],
                    "Filter": s["doc_type"] or "",
                    "Status": s["status"],
                    "New excerpts": ", ".join(s["delivered"]),
                }
                for s in review["searches"]
            ],
            hide_index=True,
        )
    reason = st.text_input("Reason (optional, recorded with the decision)", key=f"review_reason_{review['review_id']}")
    approve, reject = st.columns(2)
    if approve.button("✅ Approve and publish", key=f"approve_{review['review_id']}"):
        return "approve", reason
    if reject.button("⛔ Reject", key=f"reject_{review['review_id']}"):
        return "reject", reason
    return None


def _render_latest(info: ThreadInfo) -> None:
    """The latest turn as persisted: its status, and its recorded result. Only a published result is shown as an
    answer; a paused, rejected or failed candidate stays behind an explicit 'inspect' switch."""
    kind, text = TURN_BANNER[info.status]
    getattr(st, kind)(f"**Turn {info.turns}: {info.status}.** {text}")
    r = info.result
    if r is None:
        st.caption("No result was recorded for this turn.")
        return
    nodes = {"record_run"} | (
        {"human_review"}
        if info.review or (info.log and info.log[-1]["turn"] == info.turns and info.log[-1]["reviewed"])
        else set()
    )
    nodes |= {"publish"} if info.status in ("approved", "completed", "rejected", "failed") else set()
    if info.status in ("approved", "completed"):
        _render_agentic_result(r)
        _render_graph(r, DRAWING, nodes)
    elif st.checkbox(
        "Inspect the unpublished candidate (reviewer view)",
        value=False,
        key=f"inspect_{info.thread_id}_{info.checkpoint_id}",
    ):
        _render_agentic_result(r)
        _render_graph(r, DRAWING, nodes)


def _conversation_action(
    action: tuple[str, str],
    scenario: Scenario,
    settings: Settings,
    client,
    params: dict,
    config: ThreadConfig,
    review: bool,
    info: ThreadInfo | None,
    seen: str | None,
    seen_review: dict | None,
) -> ThreadTurn | None:
    """Run one user action against what the user saw (``seen`` checkpoint, ``seen_review``); the conversation
    layer refuses it if the thread has moved on, is busy, or its inputs changed."""
    kind, reason = action
    with open_store() as saver:
        if kind == "delete":
            delete_thread(saver, info.thread_id, checkpoint_id=seen)
            return None
        if kind in ("approve", "reject"):  # the thread's own recorded configuration; no retrieval needed
            decision = {
                "thread_id": info.thread_id,
                "turn": seen_review["turn"],
                "review_id": seen_review["review_id"],
                "decision": kind,
                "reason": reason,
            }
            return decide_review(saver, info.thread_id, scenario, decision, checkpoint_id=seen, settings=settings)
        if params["generation"] == "live":
            spend_consent()  # one confirmation, one turn
        embedder, reranker = retrieval_models(params["backend"], params["mode"], params["rerank"])
        thread_id = info.thread_id if info else new_thread_id()
        kw = dict(new=info is None, checkpoint_id=seen, review=review, reranker=reranker, settings=settings)
        if params["backend"] == "mcp":  # one server process for this question; closed when the turn ends or pauses
            mcp_config = expected_config(
                mode=params["mode"],
                top_k=params["top_k"],
                candidates=params["candidates"],
                rerank=params["rerank"],
                index="qdrant",
            )
            with McpRetrieval(
                server_parameters(scenario.name, mcp_config, qdrant_url()), scenario, mcp_config
            ) as backend:
                return ask_in_thread(
                    saver,
                    thread_id,
                    client,
                    embedder,
                    scenario,
                    params["question"],
                    config,
                    retrieval_backend=backend,
                    **kw,
                )
        return ask_in_thread(saver, thread_id, client, embedder, scenario, params["question"], config, **kw)


def render_conversation(
    scenario: Scenario,
    settings: Settings,
    client,
    params: dict,
    chunking: ChunkingConfig,
    can_ask: bool,
    retrieval_problem: str = "",
) -> None:
    """Stateful LangGraph mode: threads with bounded memory, SQLite checkpoints and optional human review. Listing,
    inspecting, deciding and deleting need no retrieval; only a new question does. Every model call, decision and
    deletion needs a button press and refers to the checkpoint the user saw; a rerun only reads stored state."""
    config = thread_config(params, chunking)
    st.caption(
        f"Each conversation is a LangGraph thread bound to this scenario and its settings, checkpointed in "
        f"SQLite (`{default_db_path()}`, outside Git; local storage only). The last {MEMORY_TURNS} published "
        f"answers (at most {MEMORY_CHARS:,} characters) are given to the model as context, never as evidence: "
        "each question searches and cites anew."
    )
    review = st.checkbox("Human review before publishing", value=False, key=f"conv_review_{scenario.name}")
    selected = st.session_state.setdefault(THREAD_KEY, {})
    shown = st.session_state.setdefault(SHOWN_KEY, {})
    try:
        with open_store() as saver:
            threads = {t.thread_id: t for t in list_threads(saver, scenario.name)}
    except Exception as exc:
        st.error(f"The conversation store could not be opened: {type(exc).__name__}: {exc}")
        return
    options = [NEW_THREAD, *threads]
    current = selected.get(scenario.name)
    choice = st.selectbox(
        "Conversation",
        options,
        index=options.index(current) if current in options else 0,
        format_func=lambda i: i if i == NEW_THREAD else thread_label(threads[i]),
    )
    info = threads.get(choice)
    if current and current not in threads:
        st.info("The conversation selected earlier no longer exists (it was deleted).")
    selected[scenario.name] = info.thread_id if info else None
    seen, seen_review, action = None, None, None
    if info:  # an action pressed in this run refers to what the previous run showed, never silently to the latest
        pending = {"turn": info.review["turn"], "review_id": info.review["review_id"]} if info.review else None
        before = shown.get(info.thread_id, {"checkpoint": info.checkpoint_id, "review": pending})
        seen, seen_review = before["checkpoint"], before["review"]
        shown[info.thread_id] = {"checkpoint": info.checkpoint_id, "review": pending}
        if seen_review and seen_review != pending:  # the review the user saw is gone: still answer their click
            rid = seen_review["review_id"]
            for verdict in ("approve", "reject"):
                if st.session_state.get(f"{verdict}_{rid}"):
                    action = (verdict, st.session_state.get(f"review_reason_{rid}", ""))
    if info:
        st.caption(
            f"Thread `{info.thread_id}` · status **{info.status}** · {info.turns} turn(s) · checkpoint "
            f"`{info.checkpoint_id}` ({info.checkpoints} stored) · memory {len(info.memory)}/{MEMORY_TURNS} · "
            f"updated {info.updated_at}"
        )
        st.caption(
            f"This conversation's settings: {thread_settings(info.config)}. A follow-up must use the same settings."
        )
        if info.memory:
            st.dataframe(memory_rows(info), hide_index=True)
        with st.expander(f"Turn log ({len(info.log)})"):
            st.dataframe(turn_log_rows(info), hide_index=True)
        _render_latest(info)
        if info.review:
            action = _render_review(info) or action
        if st.button("🗑 Delete this conversation and its checkpoints", key=f"delete_{info.thread_id}"):
            action = ("delete", "")
    attempt = st.session_state.get(ATTEMPT_KEY)
    if attempt and (attempt["scenario"], attempt["thread_id"], attempt["checkpoint_id"]) == (
        scenario.name,
        info.thread_id if info else None,
        info.checkpoint_id if info else "",
    ):
        st.error(f"Not run: “{attempt['question']}” — {attempt['error']}. Nothing was recorded and no turn was used.")
    if retrieval_problem:
        st.warning(
            f"New questions need retrieval: {retrieval_problem} Saved conversations, reviews and deletion still work."
        )
    blocked = (info is not None and info.status in ("paused", "interrupted")) or not can_ask
    if (
        st.button("Ask in this conversation" if info else "Start conversation", type="primary", disabled=blocked)
        and not blocked
    ):
        if not params["question"]:
            st.warning("Enter a question.")
        elif params["candidates"] < params["top_k"]:
            st.warning("Candidate depth must be at least the final top-k.")
        else:
            action = ("ask", "")
    if action is None:
        return
    try:
        turn = _conversation_action(action, scenario, settings, client, params, config, review, info, seen, seen_review)
    except (ConversationError, ValueError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return
    if turn is not None and not turn.recorded:  # refused before it ran: keep the attempt visible after the rerun
        st.session_state[ATTEMPT_KEY] = {
            "scenario": scenario.name,
            "thread_id": info.thread_id if info else None,
            "checkpoint_id": turn.checkpoint_id,
            "question": params["question"],
            "error": turn.result.error,
        }
    else:
        st.session_state.pop(ATTEMPT_KEY, None)
        selected[scenario.name] = turn.thread_id if turn else None
    st.rerun()


def consent_tag(params: dict) -> str:
    """A short fingerprint of everything a paid run depends on: changing any of it needs a fresh confirmation."""
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]


def render_rag(scenario: Scenario, settings: Settings) -> None:
    chunking = ChunkingConfig()
    st.caption(
        "Question answering over this scenario's indexed documents: retrieve → build a budgeted context → one "
        "generation call with a structured, cited answer → deterministic citation checks. It never creates, "
        "changes or approves accounting entries."
    )
    pipeline = PIPELINE_LABELS[st.radio("Pipeline", list(PIPELINE_LABELS), key=f"rag_pipeline_{scenario.name}")]
    agentic = pipeline in ("agentic", "langgraph")
    backend, stateful = "local", False
    if pipeline == "langgraph":
        st.caption(
            "Same tools, prompt, limits and evidence rules as native Agentic RAG, orchestrated by a LangGraph "
            "StateGraph; ChatAnthropic builds the requests. Mock mode sends nothing."
        )
        backend = BACKEND_LABELS[
            st.radio("Retrieval backend", list(BACKEND_LABELS), horizontal=True, key=f"rag_backend_{scenario.name}")
        ]
        stateful = MEMORY_LABELS[
            st.radio("Memory", list(MEMORY_LABELS), horizontal=True, key=f"rag_memory_{scenario.name}")
        ]
    client, problem = None, ""  # retrieval readiness: required for new questions only
    try:
        client = get_qdrant()
        client.get_collections()
    except Exception as exc:
        problem = f"Qdrant is not reachable at {qdrant_url()} ({type(exc).__name__}). See docs/VECTOR_SEARCH_SETUP.md."
        if not stateful:
            st.error(problem)
            return
    else:
        status = _index_status(client, scenario, chunking)
        if status is None:
            problem = "the index status could not be read (see the error above)."
        elif status.state != "indexed":
            problem = (
                f"`{scenario.name}` is not indexed or the index is out of date. Index it in the 🔎 Semantic "
                "search tab first."
            )
        if problem and not stateful:
            if status is not None:
                st.warning(problem)
            return

    if pipeline == "multi_agent":
        render_multi_agent(scenario, settings, client, chunking)
        return
    if agentic:
        st.caption(
            f"The model may search up to {AGENT.max_searches} times (query and document-type filter of its "
            f"choice) within {AGENT.max_llm_calls} model calls and an API token budget of "
            f"{AGENT.token_budget:,}; the retrieval method, reranking, top-k and candidate depth below are "
            "fixed by the app. The context budget is cumulative over all searches."
        )
    question = st.text_input("Question", key=f"rag_question_{scenario.name}")
    mode = MODE_LABELS[
        st.radio("Retrieval method", list(MODE_LABELS), index=2, horizontal=True, key=f"rag_mode_{scenario.name}")
    ]
    rerank = st.checkbox("Rerank with the cross-encoder", value=True, key=f"rag_rerank_{scenario.name}")
    c1, c2, c3 = st.columns(3)
    top_k = int(
        c1.number_input(
            "Final top-k", min_value=1, max_value=20, value=DEFAULT_TOP_K, step=1, key=f"rag_top_k_{scenario.name}"
        )
    )
    candidates = int(
        c2.number_input(
            "Candidate depth",
            min_value=1,
            max_value=MAX_TOP_K,
            value=DEFAULT_CANDIDATES,
            step=1,
            key=f"rag_candidates_{scenario.name}",
        )
    )
    budget = int(
        c3.number_input(
            "Context budget (estimated tokens)",
            min_value=100,
            max_value=20000,
            value=DEFAULT_CONTEXT_BUDGET,
            step=100,
            key=f"rag_budget_{scenario.name}",
        )
    )
    labels = AGENTIC_GENERATION_LABELS if agentic else GENERATION_LABELS
    suffix = f"_{pipeline}" if agentic else ""
    generation = labels[st.radio("Answer generation", list(labels), key=f"rag_generation{suffix}_{scenario.name}")]
    params = {
        "scenario": scenario.name,
        "question": question.strip(),
        "mode": mode,
        "rerank": rerank,
        "top_k": top_k,
        "candidates": candidates,
        "budget": budget,
        "generation": generation,
        "pipeline": pipeline,
        "backend": backend,
    }
    calls = f"up to {AGENT.max_llm_calls} live API calls" if agentic else "one live API call"
    # One confirmation authorizes one paid run of exactly these settings: the key changes after each paid run and
    # with any setting (or the question), so an earlier confirmation never carries over. Mock needs none.
    live_allowed = generation == "mock" or st.checkbox(
        f"I allow {calls} to `{settings.model}` (thinking {settings.thinking}, effort {settings.effort}, "
        f"max_tokens {settings.max_tokens}) for {'this turn' if stateful else 'this run'}",
        value=False,
        key=consent_key(f"rag_live{suffix}_{scenario.name}_{'thread' if stateful else 'run'}_{consent_tag(params)}"),
    )
    if backend == "mcp":  # the server loads its own models (BM25 over the Qdrant index needs no embedding model)
        models_ready = not missing_models(mode, rerank, "qdrant")
    else:
        models_ready = (mode == "bm25" or is_model_cached()) and (not rerank or is_reranker_cached())
    if not models_ready:
        st.info(
            "A required model is not in the local cache. Allow its one-time download in the 🔎 Semantic search tab."
        )
    if stateful:
        render_conversation(
            scenario, settings, client, params, chunking, live_allowed and models_ready and not problem, problem
        )
        return

    if st.button("Ask", type="primary", disabled=not (live_allowed and models_ready)) and live_allowed:
        if not params["question"]:
            st.warning("Enter a question.")
        elif candidates < top_k:
            st.warning("Candidate depth must be at least the final top-k.")
        else:
            try:
                embedder, reranker = retrieval_models(backend, mode, rerank)
            except Exception as exc:
                st.error(f"Could not load a model: {type(exc).__name__}: {exc}")
            else:
                if generation == "live":
                    spend_consent()  # this confirmation is used up by this run, whatever its outcome
                if agentic:
                    kw = dict(
                        mode=mode,
                        reranker=reranker,
                        top_k=top_k,
                        candidates=candidates,
                        agent=dataclasses.replace(AGENT, context_budget=budget),
                        generation=generation,
                        settings=settings,
                        chunking=chunking,
                    )
                    if backend == "mcp":  # the server uses the same Qdrant collection; launched for this run only
                        config = expected_config(
                            mode=mode, top_k=top_k, candidates=candidates, rerank=rerank, index="qdrant"
                        )
                        target = server_parameters(scenario.name, config, qdrant_url())
                        with McpRetrieval(target, scenario, config) as mcp_backend:
                            result = ask_langgraph(
                                client, embedder, scenario, params["question"], retrieval_backend=mcp_backend, **kw
                            )
                    else:
                        run = ask_langgraph if pipeline == "langgraph" else ask_agentic
                        result = run(client, embedder, scenario, params["question"], **kw)
                else:
                    result = ask(
                        client,
                        embedder,
                        scenario,
                        params["question"],
                        mode=mode,
                        reranker=reranker,
                        top_k=top_k,
                        candidates=candidates,
                        context_budget=budget,
                        generation=generation,
                        settings=settings,
                        chunking=chunking,
                    )
                st.session_state[RAG_KEY] = {**params, "result": result}

    stored = st.session_state.get(RAG_KEY)
    if not stored or stored["scenario"] != scenario.name:
        return
    if any(stored.get(k) != v for k, v in params.items()):
        st.caption(
            "The question or settings changed since the last answer; press Ask to run again "
            "(nothing is sent automatically)."
        )
        return
    result = stored["result"]
    if isinstance(result, AgenticResult):
        _render_agentic_result(result)
        if isinstance(result, LangGraphResult):
            _render_graph(result)
    else:
        _render_rag_result(result)


# ------------------------------------------------------------------ multi-agent review (offline demonstration)

MULTI_AGENT_KEY = "multi_agent_result"
OWN_QUESTION = "Your question (offline stand-ins: mock researcher and mock reviewer)"
PUBLISH_NOTE = "Reviewer approval is not proof of correctness and not a human approval."


def multi_agent_usage_rows(result: MultiAgentResult) -> list[dict]:
    return [
        {
            "Role": role,
            "Model calls": u["model_calls"],
            "Searches": u.get("searches", ""),
            "Input tokens": u["input_tokens"],
            "Output tokens": u["output_tokens"],
            "Est. cost (USD)": u["est_cost_usd"],
            "Generation latency (ms)": u.get("latency_ms"),
        }
        for role, u in result.usage_by_role.items()
    ]


def multi_agent_review_rows(result: MultiAgentResult) -> list[dict]:
    return [
        {
            "Round": r["round"],
            "Decision": r.get("decision", "invalid"),
            "Explanation": r.get("explanation", ""),
            "Missing evidence": "; ".join(r.get("missing_evidence", [])),
            "Unsupported claims": "; ".join(r.get("unsupported_claims", [])),
            "Revision feedback": r.get("revision_feedback", ""),
            "Problem": r.get("problem", ""),
        }
        for r in result.reviews
    ]


def render_multi_agent(scenario: Scenario, settings: Settings, client, chunking: ChunkingConfig) -> None:
    st.caption(
        "A researcher (the LangGraph agent above, unchanged) answers; a reviewer (a separate model role with "
        "its own prompt and a strict submit_review tool) accepts, asks for one revision or holds; a "
        "deterministic supervisor (plain code, not a model) decides. Limits are shared by both roles. Local "
        "in-process retrieval only; no conversation threads or human-review interrupts."
    )
    st.info(
        "Offline demonstration: no API call. The researcher is a deterministic stand-in and the reviewer a "
        "deterministic stand-in or scripted responses, so this shows orchestration (routing, the one revision, "
        "the citation gate, the shared budget), not model intelligence or answer quality."
    )
    demos = {f"Scripted: {d.title}": d for d in DEMOS if d.scenario == scenario.name}
    choice = st.radio("Demonstration", [OWN_QUESTION, *demos], key=f"ma_demo_{scenario.name}")
    demo = demos.get(choice)
    if demo is None:
        question = st.text_input("Question", key=f"ma_question_{scenario.name}").strip()
    else:
        question = demo.question
        st.markdown(f"**Question:** {question} · scripted reviewer responses, expected end: `{demo.expected}`")
    rerank = is_reranker_cached()
    ready = is_model_cached()
    if not ready:
        st.info(
            "The embedding model is not in the local cache. Allow its one-time download in the 🔎 Semantic search tab."
        )
    if st.button("Run the multi-agent workflow", type="primary", disabled=not ready):
        if not question:
            st.warning("Enter a question.")
        else:
            try:
                embedder, reranker = retrieval_models("local", "hybrid", rerank)
            except Exception as exc:
                st.error(f"Could not load a model: {type(exc).__name__}: {exc}")
            else:
                kw = {"limits": demo.limits, "top_k": demo.top_k, "model_client": demo.client()} if demo else {}
                result = ask_multi_agent(
                    client,
                    embedder,
                    scenario,
                    question,
                    reranker=reranker,
                    generation="mock",
                    settings=settings,
                    chunking=chunking,
                    **kw,
                )
                st.session_state[MULTI_AGENT_KEY] = {
                    "scenario": scenario.name,
                    "choice": choice,
                    "question": question,
                    "result": result,
                }
    stored = st.session_state.get(MULTI_AGENT_KEY)
    if stored and (stored["scenario"], stored["choice"], stored["question"]) == (scenario.name, choice, question):
        _render_multi_agent_result(stored["result"])


def _render_multi_agent_result(result: MultiAgentResult) -> None:
    if result.published:
        st.success(f"**PUBLISHED** (`{result.termination}`). {PUBLISH_NOTE}")
        _render_answer(result)
        _render_citations(result)
    else:
        st.error(
            f"**NOT PUBLISHED** (`{result.termination}`): {result.error}. The candidates below are kept for "
            "diagnostics only."
        )
    st.markdown("**Route through the supervisor graph**")
    st.graphviz_chart(graph_dot(set(result.route), WORKFLOW))
    st.dataframe(graph_event_rows(result), hide_index=True)
    for c in result.candidates:
        with st.expander(
            f"Round {c['round']} candidate: {c['status'] or c['termination']} · citation check "
            f"{c['citation_state']} · {c['model_calls']} model call(s), {c['searches']} search(es)"
        ):
            st.markdown(f"> {c['answer'] or c['error']}")
            if c["citation_problems"]:
                st.error("Citation check: " + " ".join(c["citation_problems"]))
            st.dataframe(
                [
                    {"Chunk": x["chunk_id"], "Quote": x["quote"], "Verified": x["verified"], "Problem": x["problem"]}
                    for x in c["citation_checks"]
                ],
                hide_index=True,
            )
    if result.reviews:
        st.markdown("**Reviewer decisions and feedback**")
        st.dataframe(multi_agent_review_rows(result), hide_index=True)
    st.markdown(
        "**Usage per role** (limits shared by both roles: "
        + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in result.limits.items())
        + ")"
    )
    st.dataframe(multi_agent_usage_rows(result), hide_index=True)
    st.caption(
        f"Workflow wall clock {result.timings_ms.get('total', 0):,.0f} ms (retrieval, both roles' model calls "
        "and orchestration); generation latency above counts model calls only."
    )
    with st.expander("Structured handoffs between the roles"):
        st.json(result.handoffs)
    with st.expander("Mermaid source of the supervisor graph (generated locally)"):
        st.code(workflow_mermaid(), language=None)


# ------------------------------------------------------------------ evaluation & observability (read-only)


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


def main() -> None:
    st.set_page_config(page_title="LedgerWizard", page_icon="📒", layout="wide")
    settings = Settings.from_env()
    names = list_scenarios()
    scenarios = {n: load_scenario(n) for n in names}
    name, run_clicked, replay_path = render_sidebar(settings, names, scenarios)
    render_mode_banner(settings)

    scenario = scenarios[name]
    results: dict[str, RunResult] = st.session_state.setdefault("results", {})
    if run_clicked:
        if settings.mode == "live":
            spend_consent()  # the confirmation is used up by this run, whatever its outcome
        with st.spinner("Running agent…"):
            results[name] = run_scenario(name, settings)
    elif replay_path is not None:
        results[name] = replay_trace(replay_path)
    result = results.get(name)

    st.header(scenario.title)
    st.caption(scenario.description)
    tab_in, tab_run, tab_entries, tab_fs, tab_search, tab_rag, tab_evals = st.tabs(
        [
            "📄 Inputs",
            "🤖 Agent run",
            "🧾 Entries & validation",
            "📊 Provisional statements",
            "🔎 Semantic search",
            "💬 Ask documents (RAG)",
            "📈 Evaluation & observability",
        ]
    )
    with tab_in:
        render_inputs(scenario)
    with tab_search:
        render_semantic_search(scenario)
    with tab_rag:
        render_rag(scenario, settings)
    with tab_evals:
        render_evals()
    if result is None:
        for tab in (tab_run, tab_entries, tab_fs):
            tab.info("Press **▶ Run agent** in the sidebar.")
        return
    with tab_run:
        render_trace_info(result)
        render_run(result.run)
    with tab_entries:
        render_entries(result, scenario.context)
    with tab_fs:
        render_statements(result, scenario.context.currency)


if __name__ == "__main__":
    main()
