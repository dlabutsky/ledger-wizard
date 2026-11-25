"""LedgerWizard Streamlit demo. Presentation only: all logic lives in ledger_wizard.workflow."""

from __future__ import annotations

from decimal import Decimal

import streamlit as st

from ledger_wizard.config import Settings
from ledger_wizard.domain import JournalEntry
from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.workflow import RunResult, run_scenario

st.set_page_config(page_title="LedgerWizard", page_icon="📒", layout="wide")

STATUS_COLOR = {"validated": "green", "needs_review": "orange", "rejected": "red"}
SEVERITY_COLOR = {"error": "red", "review": "orange", "warning": "gray"}
LEDGER_BANNER = {
    "complete": (st.success, "COMPLETE — all proposed entries passed deterministic checks and the bank reconciles."),
    "partial": (st.warning, "PARTIAL — some entries are excluded or the bank does not reconcile. Statements are incomplete."),
    "incomplete": (st.error, "INCOMPLETE — the agent run did not finish successfully. Statements cover only validated entries."),
    "unavailable": (st.error, "UNAVAILABLE — no proposal was produced; no statements can be calculated."),
}


def fmt(x: Decimal | None) -> str:
    return "—" if x is None else f"{x:,.2f}"


def badge(status: str) -> str:
    return f":{STATUS_COLOR.get(status, 'gray')}[**{status}**]"


# ---------------------------------------------------------------- sidebar
settings = Settings.from_env()
names = list_scenarios()
scenarios = {n: load_scenario(n) for n in names}

with st.sidebar:
    st.title("📒 LedgerWizard")
    st.caption("AI agent that proposes evidence-grounded journal entries; deterministic Python validates and posts them.")
    name = st.radio("Scenario", names, format_func=lambda n: scenarios[n].title)
    run_clicked = st.button("▶ Run agent", type="primary", width="stretch")
    st.divider()
    st.markdown(f"**Mode:** `{settings.mode}`  \n**Model:** `{settings.model}`")
    st.caption(
        f"max_tokens {settings.max_tokens} · iterations ≤ {settings.max_iterations} · "
        f"submit retries ≤ {settings.max_submit_retries} · token budget {settings.token_budget:,} · "
        f"thinking {settings.thinking} · effort {settings.effort}"
    )

if settings.mode == "mock":
    st.info(
        "**MOCK MODE** — model responses and token usage are **scripted**, not produced by Claude. "
        "Tool execution, validation, ledger and statements run for real.",
        icon="🧪",
    )
else:
    st.error("**LIVE MODE** — real Claude API calls; costs apply.", icon="⚡")

scenario = scenarios[name]
results: dict[str, RunResult] = st.session_state.setdefault("results", {})
if run_clicked:
    with st.spinner("Running agent…"):
        results[name] = run_scenario(name, settings)
result = results.get(name)

st.header(scenario.title)
st.caption(scenario.description)

tab_in, tab_run, tab_entries, tab_fs = st.tabs(
    ["📄 Inputs", "🤖 Agent run", "🧾 Entries & validation", "📊 Provisional statements"]
)

# ---------------------------------------------------------------- inputs
with tab_in:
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
        st.dataframe(
            [{"Account": f"{k} {ctx.account(k).name}", "Balance": fmt(v)} for k, v in ctx.opening_balances.items()],
            hide_index=True,
        )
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

if result is None:
    for tab in (tab_run, tab_entries, tab_fs):
        tab.info("Press **▶ Run agent** in the sidebar.")
    st.stop()

run = result.run

# ---------------------------------------------------------------- agent run
with tab_run:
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

# ---------------------------------------------------------------- entries
with tab_entries:
    if run.proposal is None:
        st.warning("No proposal was produced.")
    else:
        ctx = scenario.context
        assessments = {a.entry_id: a for a in result.report.assessments}
        st.caption(
            "Statuses are computed by deterministic validation only (**validated** = passed checks, not "
            "'correct'). The model cannot set them. Human approval is not implemented in this MVP."
        )

        def show_entry(e: JournalEntry) -> None:
            a = assessments[e.entry_id]
            with st.container(border=True):
                st.markdown(
                    f"**{e.entry_id}** · {e.date} · `{e.event_type}` · {e.description} — {badge(a.status.value)}"
                    f" · confidence *{e.confidence}*"
                )
                st.dataframe(
                    [{
                        "Account": f"{ln.account} {acc.name if (acc := ctx.account(ln.account)) else '(unknown)'}",
                        "Debit": fmt(ln.amount) if ln.side == "debit" else "",
                        "Credit": fmt(ln.amount) if ln.side == "credit" else "",
                        "Counterparty": ln.counterparty or "",
                    } for ln in e.lines],
                    hide_index=True,
                )
                found = {(r.doc_id, r.quote) for r in a.evidence}
                for ev in e.evidence:
                    ok = "✅" if (ev.doc_id, ev.quote) in found else "❌"
                    st.markdown(f"{ok} **{ev.doc_id}**: “{ev.quote}”")
                st.caption(f"Refs: document `{e.document_ref}` · payment `{e.payment_ref or '—'}` · {e.explanation}")
                for f in a.findings:
                    color = SEVERITY_COLOR[f.severity.value]
                    st.markdown(f"- :{color}[{f.severity.value}] `{f.category}` {f.message}")

        for e in run.proposal.entries:
            show_entry(e)
        st.subheader("Issues raised by the agent")
        if run.proposal.issues:
            for issue in run.proposal.issues:
                st.warning(
                    f"**{issue.kind}** — {issue.description}  \n"
                    f"Documents: {', '.join(issue.doc_ids) or '—'} · Entries: {', '.join(issue.entry_ids) or '—'}"
                )
        else:
            st.caption("None.")
        for f in result.report.general:
            st.caption(f"{f.severity.value}: {f.message}")

# ---------------------------------------------------------------- statements
with tab_fs:
    show, text = LEDGER_BANNER[result.ledger_status]
    show(f"**PROVISIONAL** ledger status: {text}")
    for note in result.notes:
        st.markdown(f"- {note}")
    if result.balance_sheet is None:
        st.stop()
    if result.excluded:
        st.markdown(
            "**Excluded from provisional ledger:** "
            + ", ".join(f"{k} ({badge(v)})" for k, v in result.excluded.items())
        )

    st.subheader("Bank reconciliation")
    if result.bank_reconciliation:
        st.dataframe(
            [{
                "Account": r.account, "Date": str(r.date),
                "Bank statement (source document)": fmt(r.statement_balance),
                "Provisional ledger": fmt(r.ledger_balance),
                "Unreconciled difference": fmt(r.difference),
                "Status": r.status, "Note": r.note,
            } for r in result.bank_reconciliation],
            hide_index=True,
        )
    else:
        st.caption("Not available: no verified bank statement balance.")

    left, right = st.columns(2)
    with left:
        pnl = result.profit_and_loss
        st.subheader("Profit and loss (provisional)")
        rows = [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in pnl.revenue]
        rows.append({"Line": "Total revenue", "EUR": fmt(pnl.total_revenue)})
        rows += [{"Line": f"{x.code} {x.name}", "EUR": fmt(-x.amount)} for x in pnl.expenses]
        rows.append({"Line": "Total expenses", "EUR": fmt(-pnl.total_expenses)})
        rows.append({"Line": "Net income", "EUR": fmt(pnl.net_income)})
        st.dataframe(rows, hide_index=True)

        tb = result.trial_balance
        st.subheader("Trial balance (provisional)")
        rows = [{"Account": f"{r.code} {r.name}", "Debit": fmt(r.debit) if r.debit else "",
                 "Credit": fmt(r.credit) if r.credit else ""} for r in tb.rows]
        rows.append({"Account": "Total", "Debit": fmt(tb.total_debit), "Credit": fmt(tb.total_credit)})
        st.dataframe(rows, hide_index=True)
        st.caption("Balanced ✅" if tb.balanced else "NOT balanced ❌")

    with right:
        bs = result.balance_sheet
        st.subheader("Balance sheet (provisional)")
        rows = [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in bs.assets]
        rows.append({"Line": "Total assets", "EUR": fmt(bs.total_assets)})
        rows += [{"Line": f"{x.code} {x.name}", "EUR": fmt(x.amount)} for x in bs.liabilities]
        rows.append({"Line": "Total liabilities", "EUR": fmt(bs.total_liabilities)})
        rows += [{"Line": f"{x.code} {x.name}".strip(), "EUR": fmt(x.amount)} for x in bs.equity]
        rows.append({"Line": "Total equity", "EUR": fmt(bs.total_equity)})
        st.dataframe(rows, hide_index=True)
        st.caption("Assets = Liabilities + Equity ✅" if bs.balanced else "Does NOT balance ❌")

    with st.expander("General ledger (provisional)"):
        for acc in result.general_ledger:
            st.markdown(f"**{acc.code} {acc.name}** — opening {fmt(acc.opening)}, closing {fmt(acc.closing)}")
            if acc.rows:
                st.dataframe(
                    [{"Date": str(r.date), "Entry": r.entry_id, "Description": r.description,
                      "Debit": fmt(r.debit) if r.debit else "", "Credit": fmt(r.credit) if r.credit else "",
                      "Balance": fmt(r.balance)} for r in acc.rows],
                    hide_index=True,
                )
