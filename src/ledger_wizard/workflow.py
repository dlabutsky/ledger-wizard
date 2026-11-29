"""End-to-end workflow: agent run -> independent revalidation -> provisional statements.

Entry point for any interface (Streamlit, CLI, API). Never trusts statuses or
validation results produced during the agent run: the final proposal is
revalidated here from scratch.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ledger_wizard.accounting.ledger import (
    LedgerAccount,
    TrialBalance,
    general_ledger,
    post,
    trial_balance,
)
from ledger_wizard.accounting.statements import (
    BalanceSheet,
    BankReconciliation,
    ProfitAndLoss,
    balance_sheet,
    bank_reconciliation,
    profit_and_loss,
)
from ledger_wizard.accounting.validation import eligible_entries, validate
from ledger_wizard.agent.llm import LiveClient, ScriptedClient
from ledger_wizard.agent.loop import AgentRun, ModelClient, run_agent
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import EntryStatus, Proposal, SourceDocument, ValidationReport
from ledger_wizard.ingestion import SCENARIOS_DIR, Scenario, load_scenario
from ledger_wizard.traces import (
    ReplayReport,
    build_trace,
    compare_runs,
    compatibility_issues,
    default_trace_dir,
    load_trace,
    replay_client,
    replay_settings,
    save_trace,
)

LedgerStatus = Literal["complete", "partial", "incomplete", "unavailable"]


class RunResult(BaseModel):
    scenario: str
    run: AgentRun
    ledger_status: LedgerStatus
    notes: list[str]
    report: ValidationReport | None = None
    posted_entry_ids: list[str] = []
    excluded: dict[str, str] = {}  # entry_id -> status
    balances: dict[str, Decimal] = {}
    general_ledger: list[LedgerAccount] = []
    trial_balance: TrialBalance | None = None
    profit_and_loss: ProfitAndLoss | None = None
    balance_sheet: BalanceSheet | None = None
    bank_reconciliation: list[BankReconciliation] = []
    # Informational only: documents no entry, issue or bank claim refers to. Some are legitimately
    # non-accounting (quotes, memos, opening trial balances); others may be missed events.
    unreferenced_documents: list[str] = []
    trace_path: str = ""  # set when the run was recorded
    replay: ReplayReport | None = None  # set when this result re-executes a recorded trace


def make_client(scenario_name: str, settings: Settings) -> ModelClient:
    if settings.mode == "live":
        return LiveClient(settings)
    if settings.mode == "mock":
        return ScriptedClient.from_file(SCENARIOS_DIR / scenario_name / "mock_run.json")
    raise ValueError(f"unknown mode {settings.mode!r}")


def run_scenario(
    name: str, settings: Settings | None = None, client: ModelClient | None = None
) -> RunResult:
    settings = settings or Settings.from_env()
    scenario = load_scenario(name)
    client = client or make_client(name, settings)
    run = run_agent(client, Toolbox(scenario.context, scenario.documents), settings, mode=settings.mode)
    result = build_result(scenario, run)
    if settings.mode == "live" and settings.record_traces:  # mock runs are already scripted
        try:
            result.trace_path = str(save_trace(build_trace(scenario, settings, run), default_trace_dir()))
        except OSError as exc:  # a failed recording must not lose the run result
            result.notes.append(f"Trace could not be saved: {exc}")
    return result


def replay_trace(path: Path) -> RunResult:
    """Re-execute a recorded run offline: recorded model responses, current tools and validation."""
    trace = load_trace(path)
    scenario = load_scenario(trace["scenario"])
    run = run_agent(replay_client(trace), Toolbox(scenario.context, scenario.documents),
                    replay_settings(trace), mode="replay")
    result = build_result(scenario, run)
    recorded = trace["run"]
    result.replay = ReplayReport(
        trace=str(path), recorded_at=recorded["started_at"], recorded_mode=recorded["mode"],
        recorded_model=recorded["model"], compatibility=compatibility_issues(trace, scenario),
        differences=compare_runs(recorded, run),
    )
    return result


def unreferenced_documents(proposal: Proposal, documents: list[SourceDocument]) -> list[str]:
    """IDs of documents cited by no entry evidence, issue or bank balance claim (diagnostic, not an error)."""
    cited = {ev.doc_id for e in proposal.entries for ev in e.evidence}
    cited |= {d for issue in proposal.issues for d in issue.doc_ids}
    cited |= {b.evidence.doc_id for b in proposal.bank_balances}
    return [d.doc_id for d in documents if d.doc_id not in cited]


def build_result(
    scenario: Scenario, run: AgentRun, approved_ids: frozenset[str] = frozenset()
) -> RunResult:
    ctx, docs = scenario.context, scenario.documents
    notes: list[str] = []
    if not run.accepted:
        notes.append(
            f"Agent run did not complete successfully (termination: {run.termination}). "
            "Statements, if shown, cover only entries that passed validation and are incomplete."
        )
    if run.proposal is None:
        notes.append("No proposal was produced; no provisional statements available.")
        return RunResult(scenario=scenario.name, run=run, ledger_status="unavailable", notes=notes)

    # Independent revalidation: never reuse the agent-time validation result.
    report = validate(run.proposal, ctx, docs)
    posted = eligible_entries(run.proposal, report, approved_ids)
    posted_ids = {e.entry_id for e in posted}
    excluded = {
        a.entry_id: a.status.value for a in report.assessments if a.entry_id not in posted_ids
    }
    if excluded:
        notes.append(
            f"{len(excluded)} entr{'y' if len(excluded) == 1 else 'ies'} excluded from the provisional "
            "ledger (rejected or awaiting review)."
        )

    balances = post(ctx.opening_balances, posted)
    recs = bank_reconciliation(ctx, run.proposal.bank_balances, posted, docs)
    for r in recs:
        if r.status != "reconciled":
            notes.append(
                f"Bank {r.account} at {r.date} ({r.doc_id}): {r.status} (difference {r.difference}). {r.note}".strip()
            )
    issues = run.proposal.issues
    if issues:
        notes.append(f"{len(issues)} unresolved issue(s) raised by the agent require human review.")
    if not run.proposal.entries:
        notes.append("No accounting events were proposed.")

    # COMPLETE only if: the run succeeded, every entry validated and posted, no open
    # issues, and every bank statement reconciles against a verified closing balance.
    # (Bank statements without a verified claim appear in recs as 'unavailable'.)
    if not run.accepted:
        status: LedgerStatus = "incomplete"
    elif (
        excluded
        or issues
        or any(a.status != EntryStatus.VALIDATED for a in report.assessments)
        or any(r.status != "reconciled" for r in recs)
    ):
        status = "partial"
    else:
        status = "complete"

    return RunResult(
        scenario=scenario.name,
        run=run,
        ledger_status=status,
        notes=notes,
        report=report,
        posted_entry_ids=[e.entry_id for e in posted],
        excluded=excluded,
        balances=balances,
        general_ledger=general_ledger(ctx, posted),
        trial_balance=trial_balance(ctx, balances),
        profit_and_loss=profit_and_loss(ctx, balances),
        balance_sheet=balance_sheet(ctx, balances),
        bank_reconciliation=recs,
        unreferenced_documents=unreferenced_documents(run.proposal, docs),
    )
