"""LedgerWizard Streamlit demo. Presentation only: all logic lives in ledger_wizard.workflow.

Structure: pure row builders (tables as lists of dicts) + small render functions + main().
"""

from __future__ import annotations

import os
import time
from decimal import Decimal
from pathlib import Path

import streamlit as st

from ledger_wizard.accounting.ledger import LedgerAccount, TrialBalance
from ledger_wizard.accounting.statements import BalanceSheet, BankReconciliation, ProfitAndLoss
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.config import Settings
from ledger_wizard.domain import AccountingContext, EntryAssessment, JournalEntry
from ledger_wizard.ingestion import Scenario, list_scenarios, load_scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.cli import DEFAULT_QDRANT_URL, connect
from ledger_wizard.retrieval.embedding import BgeEmbedder, default_cache_dir, is_model_cached
from ledger_wizard.retrieval.examples import ExampleQuery, examples_for, expected_rank
from ledger_wizard.retrieval.store import COLLECTION, SearchHit, index_scenario, index_status, search_documents
from ledger_wizard.traces import default_trace_dir, list_traces
from ledger_wizard.workflow import RunResult, replay_trace, run_scenario

STATUS_COLOR = {"validated": "green", "needs_review": "orange", "rejected": "red"}
SEVERITY_COLOR = {"error": "red", "review": "orange", "warning": "gray"}
LEDGER_BANNER = {  # status -> (streamlit element name, text)
    "complete": ("success", "COMPLETE — all proposed entries passed deterministic checks and the bank reconciles. "
                 "This does not guarantee that the model found every economic event in the documents."),
    "partial": ("warning", "PARTIAL — some entries are excluded, issues are open, or the bank does not reconcile. Statements are incomplete."),
    "incomplete": ("error", "INCOMPLETE — the agent run did not finish successfully. Statements cover only validated entries."),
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
        rows.append({
            "Account": f"{ln.account} {acc.name if acc else '(unknown)'}",
            "Debit": fmt(ln.amount) if ln.side == "debit" else "",
            "Credit": fmt(ln.amount) if ln.side == "credit" else "",
            "Counterparty": ln.counterparty or "",
        })
    return rows


def evidence_lines(entry: JournalEntry, assessment: EntryAssessment) -> list[str]:
    found = {(r.doc_id, r.quote) for r in assessment.evidence}
    return [
        f"{'✅' if (ev.doc_id, ev.quote) in found else '❌'} **{ev.doc_id}**: “{ev.quote}”" for ev in entry.evidence
    ]


def recon_rows(recs: list[BankReconciliation]) -> list[dict]:
    return [{
        "Account": r.account, "Date": str(r.date),
        "Bank statement (source document)": fmt(r.statement_balance),
        "Provisional ledger": fmt(r.ledger_balance),
        "Unreconciled difference": fmt(r.difference),
        "Status": r.status, "Note": r.note,
    } for r in recs]


def pnl_rows(pnl: ProfitAndLoss) -> list[dict]:
    rows = [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in pnl.revenue]
    rows.append({"Line": "Total revenue", "EUR": fmt(pnl.total_revenue)})
    rows += [{"Line": f"{x.code} {x.name}", "EUR": fmt(-x.amount)} for x in pnl.expenses]
    rows.append({"Line": "Total expenses", "EUR": fmt(-pnl.total_expenses)})
    rows.append({"Line": "Net income", "EUR": fmt(pnl.net_income)})
    return rows


def tb_rows(tb: TrialBalance) -> list[dict]:
    rows = [{"Account": f"{r.code} {r.name}", "Debit": amount_or_blank(r.debit),
             "Credit": amount_or_blank(r.credit)} for r in tb.rows]
    rows.append({"Account": "Total", "Debit": fmt(tb.total_debit), "Credit": fmt(tb.total_credit)})
    return rows


def bs_rows(bs: BalanceSheet) -> list[dict]:
    rows = [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in bs.assets]
    rows.append({"Line": "Total assets", "EUR": fmt(bs.total_assets)})
    rows += [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in bs.liabilities]
    rows.append({"Line": "Total liabilities", "EUR": fmt(bs.total_liabilities)})
    rows += [{"Line": f"{x.code} {x.name}".strip(), "EUR": fmt(x.amount)} for x in bs.equity]
    rows.append({"Line": "Total equity", "EUR": fmt(bs.total_equity)})
    return rows


def hit_rows(hits: list[SearchHit]) -> list[dict]:
    return [{
        "Rank": rank, "Cosine similarity": round(h.score, 4), "Document": h.doc_id, "Type": h.doc_type or "",
        "Chunk": h.chunk_index, "Chars": f"{h.char_start}–{h.char_end}", "Tokens": h.token_count,
        "Text": " ".join(h.text.split())[:120],
    } for rank, h in enumerate(hits, 1)]


def ledger_rows(acc: LedgerAccount) -> list[dict]:
    return [{"Date": str(r.date), "Entry": r.entry_id, "Description": r.description,
             "Debit": amount_or_blank(r.debit), "Credit": amount_or_blank(r.credit),
             "Balance": fmt(r.balance)} for r in acc.rows]


# ------------------------------------------------------------------ render functions


def render_sidebar(
    settings: Settings, names: list[str], scenarios: dict[str, Scenario]
) -> tuple[str, bool, Path | None]:
    """Returns (scenario name, run clicked, trace to replay or None)."""
    with st.sidebar:
        st.title("📒 LedgerWizard")
        st.caption("AI agent that proposes evidence-grounded journal entries; deterministic Python validates and posts them.")
        name = st.radio("Scenario", names, format_func=lambda n: scenarios[n].title)
        run_clicked = st.button("▶ Run agent", type="primary", width="stretch")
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
                [{"Code": a.code, "Name": a.name, "Type": a.type.value, "Class": a.account_class} for a in ctx.accounts],
                hide_index=True,
            )
        with st.expander("Posting rules"):
            st.dataframe(
                [{"Event type": k, "Kind": r.kind, "Debit": ", ".join(r.debit), "Credit": ", ".join(r.credit)}
                 for k, r in ctx.posting_rules.items()],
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
    st.caption(f"Started {run.started_at or '—'} · duration {run.duration_ms:,.0f} ms · "
               f"model call latency (ms): {latencies}")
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
        st.error("**Diagnostic replay, not a reproduction** — inputs or configuration differ from the recording:\n"
                 + "\n".join(f"- {c}" for c in rep.compatibility))
    if rep.differences:
        st.error("Execution results differ from the recorded run:\n" + "\n".join(f"- {d}" for d in rep.differences))
    elif rep.compatibility:
        st.warning("Execution results match the recording, but because the inputs differ this does not "
                   "reproduce the recorded run.")
    else:
        st.success("**Exact reproduction** — compatible inputs and identical execution results "
                   "(same tool results and termination).")


def render_entry(entry: JournalEntry, assessment: EntryAssessment, ctx: AccountingContext) -> None:
    with st.container(border=True):
        st.markdown(
            f"**{entry.entry_id}** · {entry.date} · `{entry.event_type}` · {entry.description} — "
            f"{badge(assessment.status.value)} · confidence *{entry.confidence}*"
        )
        st.dataframe(entry_line_rows(entry, ctx), hide_index=True)
        for line in evidence_lines(entry, assessment):
            st.markdown(line)
        st.caption(f"Refs: document `{entry.document_ref}` · payment `{entry.payment_ref or '—'}` · {entry.explanation}")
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


def render_statements(result: RunResult) -> None:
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
        st.dataframe(pnl_rows(result.profit_and_loss), hide_index=True)
        st.subheader("Trial balance (provisional)")
        st.dataframe(tb_rows(result.trial_balance), hide_index=True)
        st.caption("Balanced ✅" if result.trial_balance.balanced else "NOT balanced ❌")
    with right:
        st.subheader("Balance sheet (provisional)")
        st.dataframe(bs_rows(result.balance_sheet), hide_index=True)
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


@st.cache_resource(show_spinner=False)
def get_qdrant():
    return connect()


def qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)


RESULTS_KEY = "semantic_results"


def rank_check(example: ExampleQuery | None, scenario: Scenario, query: str, doc_type: str | None,
               hits: list[SearchHit]) -> tuple[bool, int | None]:
    """(applicable, rank of the expected document). Applicable only for the unedited example query and a
    document-type filter that does not exclude the expected document."""
    if example is None or query.strip() != example.query:
        return False, None
    expected_type = next((d.doc_type for d in scenario.documents if d.doc_id == example.expected_doc_id), None)
    if doc_type is not None and doc_type != expected_type:
        return False, None
    return True, expected_rank(example.expected_doc_id, [h.doc_id for h in hits])


def _index_status(client, scenario: Scenario, chunking: ChunkingConfig):
    try:
        return index_status(client, BgeEmbedder, scenario, chunking)
    except Exception as exc:
        st.error(f"Could not read the index status: {type(exc).__name__}: {exc}")
        return None


def render_semantic_search(scenario: Scenario) -> None:
    chunking = ChunkingConfig()
    st.caption("Standalone semantic retrieval (no answer generation, i.e. not RAG): real BGE embeddings in a local "
               "Qdrant server. Scores are cosine similarities (−1…1), not probabilities.")
    st.markdown(
        f"**Model** `{BgeEmbedder.model_name}` · **Dimensions** {BgeEmbedder.dim} · "
        f"**Chunks** {chunking.chunk_size} tokens, overlap {chunking.overlap} · **Collection** `{COLLECTION}`  \n"
        f"**Qdrant** `{qdrant_url()}` · [Open Qdrant Dashboard]({qdrant_url()}/dashboard)"
    )

    try:
        client = get_qdrant()
        client.get_collections()
    except Exception as exc:
        st.error(f"Qdrant is not reachable at {qdrant_url()} ({type(exc).__name__}). Start the server as described "
                 "in docs/VECTOR_SEARCH_SETUP.md, then reload this page.")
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
        f"Allow one-time model download (~65 MB) into {default_cache_dir()}", value=False)
    if not cached:
        st.info("The embedding model is not in the local cache. Indexing and search need it.")

    if st.button(f"Index / reindex `{scenario.name}`", disabled=not allow_download):
        try:
            report = index_scenario(client, get_embedder(), scenario, chunking)
        except Exception as exc:
            st.error(f"Indexing failed: {type(exc).__name__}: {exc}")
        else:
            st.success(f"Indexed {report.documents} documents → {report.chunks} chunks in {report.seconds:.2f} s "
                       f"(points {report.points_before} → {report.points_after}).")
            st.session_state.pop(RESULTS_KEY, None)  # results from the previous index are no longer valid
            status = _index_status(client, scenario, chunking)
            if status is None:
                return

    examples = examples_for(scenario.name)
    labels = ["(custom query)"] + [e.query for e in examples]
    choice = st.selectbox("Example query", labels, key=f"example_{scenario.name}")
    example = next((e for e in examples if e.query == choice), None)
    query = st.text_input("Query", value=example.query if example else "", key=f"query_{scenario.name}_{choice}")
    left, right = st.columns(2)
    top_k = int(left.number_input("Top-k", min_value=1, max_value=20, value=5, step=1))
    doc_types = sorted({d.doc_type for d in scenario.documents if d.doc_type})
    choice_type = right.selectbox("Document type", ["(all)"] + doc_types)
    doc_type = None if choice_type == "(all)" else choice_type
    if example:
        st.caption(f"Expected source: **{example.expected_doc_id}**. {example.note}")
    params = {"scenario": scenario.name, "query": query.strip(), "top_k": top_k, "doc_type": doc_type}

    if st.button("Search", type="primary", disabled=not allow_download):
        if not params["query"]:
            st.warning("Enter a query.")
        elif status.state != "indexed":
            st.warning("Index (or reindex) this scenario first.")
        else:
            try:
                started = time.perf_counter()
                hits = search_documents(client, get_embedder(), scenario, query, top_k, doc_type, chunking)
                elapsed_ms = 1000 * (time.perf_counter() - started)
            except Exception as exc:
                st.session_state.pop(RESULTS_KEY, None)
                st.error(f"Search failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state[RESULTS_KEY] = {**params, "hits": hits, "elapsed_ms": elapsed_ms}

    stored = st.session_state.get(RESULTS_KEY)
    if not stored or stored["scenario"] != scenario.name:
        return  # never show another scenario's results
    if any(stored[k] != params[k] for k in params) or status.state != "indexed":
        st.caption("The search parameters or the index changed since the last search; press Search to update.")
        return
    hits = stored["hits"]
    st.caption(f"{len(hits)} result(s) in {stored['elapsed_ms']:.0f} ms (query embedding + Qdrant search).")
    applicable, rank = rank_check(example, scenario, query, doc_type, hits)
    if applicable:
        verdict = f"rank {rank}" if rank else f"not in the top {top_k}"
        (st.success if rank == 1 else st.warning)(f"Expected {example.expected_doc_id}: {verdict}.")
    elif example:
        st.caption("Expected-document check not applicable (query edited or filtered out by the document type).")
    st.dataframe(hit_rows(hits), hide_index=True)
    for rank_no, h in enumerate(hits, 1):
        with st.expander(f"#{rank_no} · {h.score:.4f} · {h.doc_id} · chunk {h.chunk_index} · "
                         f"chars {h.char_start}–{h.char_end}"):
            st.code(h.text, language=None)
            st.json({"scenario_id": h.scenario_id, "doc_id": h.doc_id, "doc_type": h.doc_type,
                     "chunk_index": h.chunk_index, "char_start": h.char_start, "char_end": h.char_end,
                     "token_count": h.token_count, "cosine_similarity": h.score})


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
        with st.spinner("Running agent…"):
            results[name] = run_scenario(name, settings)
    elif replay_path is not None:
        results[name] = replay_trace(replay_path)
    result = results.get(name)

    st.header(scenario.title)
    st.caption(scenario.description)
    tab_in, tab_run, tab_entries, tab_fs, tab_search = st.tabs(
        ["📄 Inputs", "🤖 Agent run", "🧾 Entries & validation", "📊 Provisional statements", "🔎 Semantic search"]
    )
    with tab_in:
        render_inputs(scenario)
    with tab_search:
        render_semantic_search(scenario)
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
        render_statements(result)


if __name__ == "__main__":
    main()
