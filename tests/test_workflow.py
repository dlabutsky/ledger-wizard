"""End-to-end workflow in mock mode, and safeguards around unsuccessful runs."""

from decimal import Decimal
from pathlib import Path

import pytest
from conftest import SCENARIOS, load_expected

from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.workflow import build_result, run_scenario

MOCK = Settings(mode="mock")


@pytest.mark.parametrize("name", SCENARIOS)
def test_mock_end_to_end(name):
    _, exp = load_expected(name)
    result = run_scenario(name, MOCK)
    assert result.run.termination == "completed" and result.run.mode == "mock"
    assert {a.entry_id: a.status.value for a in result.report.assessments} == exp["statuses"]
    for code, amount in exp["closing_balances"].items():
        assert result.balances.get(code, Decimal(0)) == Decimal(amount), code
    assert result.profit_and_loss.net_income == Decimal(exp["net_income"])
    assert result.balance_sheet.total_assets == Decimal(exp["total_assets"])
    assert result.balance_sheet.total_equity == Decimal(exp["total_equity"])
    assert result.balance_sheet.balanced and result.trial_balance.balanced
    (rec,) = result.bank_reconciliation
    assert rec.status == exp["bank_reconciliation"]["status"]
    assert rec.difference == Decimal(exp["bank_reconciliation"]["difference"])
    expected_status = "complete" if name != "c_inconsistent" else "partial"
    assert result.ledger_status == expected_status


def test_scenario_b_self_corrects_and_has_one_payment():
    result = run_scenario("b_duplicate", MOCK)
    assert result.run.submit_rejections == 1
    payments = [e for e in result.run.proposal.entries if e.event_type == "supplier_payment"]
    assert len(payments) == 1 and {ev.doc_id for ev in payments[0].evidence} == {"D002", "D003"}


def test_scenario_c_excludes_payment_and_shows_bank_gap():
    result = run_scenario("c_inconsistent", MOCK)
    assert result.excluded == {"E2": "needs_review"}
    assert any("unreconciled" in n for n in result.notes)


def test_unsuccessful_run_cannot_look_successful():
    """A run that ended 'unresolved' must be flagged incomplete and must not post rejected entries."""
    scenario = load_scenario("b_duplicate")
    proposal, _ = load_expected("b_duplicate")
    proposal.entries[1].lines[1].amount = Decimal("100.00")  # unbalanced payment
    run = AgentRun(mode="mock", model="x", termination="unresolved", proposal=proposal)
    result = build_result(scenario, run)
    assert result.ledger_status == "incomplete"
    assert "E2" not in result.posted_entry_ids and result.excluded["E2"] == "rejected"
    assert any("did not complete" in n for n in result.notes)
    assert result.bank_reconciliation[0].status == "unreconciled"


def test_no_proposal_means_no_statements():
    run = AgentRun(mode="mock", model="x", termination="max_iterations")
    result = build_result(load_scenario("a_normal"), run)
    assert result.ledger_status == "unavailable"
    assert result.balance_sheet is None and result.profit_and_loss is None


def test_completed_run_is_still_revalidated():
    """Even if the run claims success, an invalid final proposal is caught by revalidation."""
    scenario = load_scenario("b_duplicate")
    proposal, _ = load_expected("b_duplicate")
    proposal.entries[0].evidence[0].quote = "Total due: EUR 9,999.00"  # tampered after 'acceptance'
    run = AgentRun(mode="mock", model="x", termination="completed", accepted=True, proposal=proposal)
    result = build_result(scenario, run)
    assert result.ledger_status != "complete"
    assert result.excluded["E1"] == "rejected" and "E1" not in result.posted_entry_ids


def test_runtime_code_never_references_expected_answers():
    src = Path(__file__).parents[1] / "src"
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "tests/expected" not in text and "expected/" not in text, path


pytestmark = pytest.mark.integration
