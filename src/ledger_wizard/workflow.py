"""End-to-end workflow: agent run -> independent revalidation -> provisional statements.

Entry point for any interface (Streamlit, CLI, API). Never trusts statuses or
validation results produced during the agent run: the final proposal is
revalidated here from scratch.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ledger_wizard import telemetry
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
from ledger_wizard.agent.llm import LiveClient, ModelClient, ScriptedClient
from ledger_wizard.agent.loop import AgentRun, run_agent
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import EntryStatus, Proposal, SourceDocument, ValidationReport
from ledger_wizard.ingestion import SCENARIOS_DIR, Scenario, load_scenario
from ledger_wizard.provenance import compare_manifests
from ledger_wizard.traces import (
    ReplayReport,
    build_trace,
    compare_runs,
    compatibility_issues,
    default_trace_dir,
    load_trace,
    recorded_trace_manifest,
    replay_client,
    replay_settings,
    save_trace,
    snapshot_differences,
    trace_manifest,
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


def _run_attributes(result: RunResult, *args: Any, **kwargs: Any) -> dict[str, Any]:
    run = result.run
    return {
        "ledgerwizard__mode": run.mode,
        "gen_ai__request__model": run.model,
        "ledgerwizard__termination": run.termination,
        "ledgerwizard__ledger_status": result.ledger_status,
        "ledgerwizard__model_calls": run.api_calls,
        "ledgerwizard__tool_calls": len(run.tool_calls),
        "gen_ai__usage__input_tokens": run.input_tokens,
        "gen_ai__usage__output_tokens": run.output_tokens,
        "ledgerwizard__est_cost_usd": run.est_cost_usd,
        "ledgerwizard__posted_entries": len(result.posted_entry_ids),
        "ledgerwizard__replay_status": result.replay.status if result.replay else None,
        "error_type": run.termination if not run.accepted else None,
    }


@telemetry.instrument(
    "invoke_agent accounting",
    start=lambda *a, **k: {"gen_ai__operation__name": "invoke_agent", "gen_ai__agent__name": "ledgerwizard-accounting"},
    end=_run_attributes,
)
def run_scenario(name: str, settings: Settings | None = None, client: ModelClient | None = None) -> RunResult:
    settings = settings or Settings.from_env()
    scenario = load_scenario(name)
    client = client or make_client(name, settings)
    run = run_agent(client, Toolbox(scenario.context, scenario.documents), settings, mode=settings.mode)
    result = build_result(scenario, run)
    if settings.mode == "live" and settings.record_traces:  # mock runs are already scripted
        try:
            trace = build_trace(
                scenario,
                settings,
                run,
                final_result_snapshot(result),
                trace_manifest(scenario, settings, run.model, client),
            )
            result.trace_path = str(save_trace(trace, default_trace_dir()))
        except OSError as exc:  # a failed recording must not lose the run result
            result.notes.append(f"Trace could not be saved: {exc}")
    return result


def replay_trace(path: Path) -> RunResult:
    """Re-execute a recorded run offline: recorded model responses, current tools and validation. Telemetry marks
    the run as a replay of its recorded mode (no provider request, no newly incurred usage)."""
    trace = load_trace(path)
    with telemetry.replaying(trace["run"]["mode"]):
        return _replay(path, trace)


@telemetry.instrument(
    "invoke_agent accounting",
    start=lambda *a, **k: {"gen_ai__operation__name": "invoke_agent", "gen_ai__agent__name": "ledgerwizard-accounting"},
    end=_run_attributes,
)
def _replay(path: Path, trace: dict) -> RunResult:
    scenario = load_scenario(trace["scenario"])
    run = run_agent(
        replay_client(trace), Toolbox(scenario.context, scenario.documents), replay_settings(trace), mode="replay"
    )
    result = build_result(scenario, run)
    recorded = trace["run"]
    snapshot = trace.get("final_result")  # None for format-1 traces: never rebuilt from current code
    required = trace.get("format", 1) >= 2  # format 2+ always records a snapshot: a missing one is a difference
    final_diffs = (
        snapshot_differences(snapshot, final_result_snapshot(result))
        if snapshot is not None
        else ["final_result: missing from a format-2 trace"]
        if required
        else []
    )
    result.replay = ReplayReport(
        trace=str(path),
        recorded_at=recorded["started_at"],
        recorded_mode=recorded["mode"],
        recorded_model=recorded["model"],
        compatibility=compatibility_issues(trace, scenario),
        differences=compare_runs(recorded, run),
        final_result=("missing" if required else "unavailable")
        if snapshot is None
        else ("different" if final_diffs else "identical"),
        final_result_differences=final_diffs,
        provenance=compare_manifests(
            recorded_trace_manifest(trace),
            trace_manifest(scenario, replay_settings(trace), recorded["model"]),
            fields=(
                "prompt_sha256",
                "tools_sha256",
                "scenarios",
                "pipeline.name",
                "model.id",
                "model.inference.thinking",
                "model.inference.effort",
                "model.inference.max_tokens",
                "agent.max_iterations",
                "agent.max_submit_retries",
                "agent.token_budget",
            ),
        ),
    )
    return result


SNAPSHOT_FIELDS = {
    "ledger_status",
    "report",
    "posted_entry_ids",
    "excluded",
    "balances",
    "trial_balance",
    "profit_and_loss",
    "balance_sheet",
    "bank_reconciliation",
}


def final_result_snapshot(result: RunResult) -> dict[str, Any]:
    """The deterministic financial outcome of a run, as JSON: validation assessments (statuses, findings, resolved
    evidence), the eligible (posted) entries, account balances, trial balance, income statement, balance sheet,
    bank reconciliation and ledger status. Excludes timings, token usage, trace paths, notes and the agent trace."""
    snapshot = json.loads(result.model_dump_json(include=SNAPSHOT_FIELDS))
    proposal = result.run.proposal
    snapshot["posted_entries"] = (
        []
        if proposal is None
        else [e.model_dump(mode="json") for e in proposal.entries if e.entry_id in set(result.posted_entry_ids)]
    )
    return snapshot


def unreferenced_documents(proposal: Proposal, documents: list[SourceDocument]) -> list[str]:
    """IDs of documents cited by no entry evidence, issue or bank balance claim (diagnostic, not an error)."""
    cited = {ev.doc_id for e in proposal.entries for ev in e.evidence}
    cited |= {d for issue in proposal.issues for d in issue.doc_ids}
    cited |= {b.evidence.doc_id for b in proposal.bank_balances}
    return [d.doc_id for d in documents if d.doc_id not in cited]


def build_result(scenario: Scenario, run: AgentRun, approved_ids: frozenset[str] = frozenset()) -> RunResult:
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
    with telemetry.span("validate accounting", ledgerwizard__entries=len(run.proposal.entries)) as check:
        report = validate(run.proposal, ctx, docs)
        telemetry.set_attributes(
            check,
            ledgerwizard__rejected=sum(a.status == EntryStatus.REJECTED for a in report.assessments),
            ledgerwizard__needs_review=sum(a.status == EntryStatus.NEEDS_REVIEW for a in report.assessments),
        )
    posted = eligible_entries(run.proposal, report, approved_ids)
    posted_ids = {e.entry_id for e in posted}
    excluded = {a.entry_id: a.status.value for a in report.assessments if a.entry_id not in posted_ids}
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
