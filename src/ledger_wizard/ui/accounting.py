"""Accounting views: sidebar, scenario inputs, the agent run and its trace, entries with their validation, and the provisional statements."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import streamlit as st

from ledger_wizard.accounting.ledger import LedgerAccount, TrialBalance
from ledger_wizard.accounting.statements import BalanceSheet, BankReconciliation, ProfitAndLoss
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.config import Settings
from ledger_wizard.domain import AccountingContext, EntryAssessment, JournalEntry
from ledger_wizard.ingestion import Scenario
from ledger_wizard.traces import default_trace_dir, list_traces
from ledger_wizard.ui.common import consent_key, fmt
from ledger_wizard.workflow import RunResult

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
