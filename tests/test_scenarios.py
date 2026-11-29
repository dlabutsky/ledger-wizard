"""Gold proposals for each scenario run through the deterministic engine.

These test the accounting engine and the scenario data, not the agent.
"""

from decimal import Decimal

import pytest
from conftest import SCENARIOS, load_expected

from ledger_wizard.accounting.ledger import general_ledger, post, trial_balance
from ledger_wizard.accounting.statements import balance_sheet, bank_reconciliation, profit_and_loss
from ledger_wizard.accounting.validation import eligible_entries, validate
from ledger_wizard.ingestion import list_scenarios, load_scenario


def test_all_scenarios_present():
    assert set(SCENARIOS) <= set(list_scenarios())


@pytest.mark.parametrize("name", SCENARIOS)
def test_gold_proposal(name):
    scenario = load_scenario(name)
    proposal, exp = load_expected(name)
    ctx, docs = scenario.context, scenario.documents

    report = validate(proposal, ctx, docs)
    assert {a.entry_id: a.status.value for a in report.assessments} == exp["statuses"]

    posted = eligible_entries(proposal, report)
    balances = post(ctx.opening_balances, posted)
    for code, amount in exp["closing_balances"].items():
        assert balances.get(code, Decimal(0)) == Decimal(amount), code

    tb = trial_balance(ctx, balances)
    assert tb.balanced

    pnl = profit_and_loss(ctx, balances)
    bs = balance_sheet(ctx, balances)
    assert pnl.net_income == Decimal(exp["net_income"])
    assert bs.total_assets == Decimal(exp["total_assets"])
    assert bs.total_liabilities == Decimal(exp["total_liabilities"])
    assert bs.total_equity == Decimal(exp["total_equity"])
    assert bs.balanced

    (rec,) = bank_reconciliation(ctx, proposal.bank_balances, posted, docs)
    exp_rec = exp["bank_reconciliation"]
    assert rec.status == exp_rec["status"]
    assert rec.statement_balance == Decimal(exp_rec["statement_balance"])
    assert rec.ledger_balance == Decimal(exp_rec["ledger_balance"])
    assert rec.difference == Decimal(exp_rec["difference"])

    gl = {a.code: a for a in general_ledger(ctx, posted)}
    assert gl["1000"].closing == balances["1000"]


def test_scenario_c_flags_overpayment_without_agent_help():
    """Even if the agent marks nothing, the open-item rule catches the EUR 200 gap."""
    scenario = load_scenario("c_inconsistent")
    proposal, _ = load_expected("c_inconsistent")
    proposal.issues = []
    proposal.entries[1].confidence = "high"
    report = validate(proposal, scenario.context, scenario.documents)
    a = report.assessments[1]
    assert a.status == "needs_review"
    assert any(f.category == "open_item" and "200" in f.message for f in a.findings)


def test_unbalanced_opening_balances_rejected(tmp_path):
    from ledger_wizard.ingestion import SCENARIOS_DIR, load_context

    src = tmp_path / "context.toml"
    text = (SCENARIOS_DIR / "b_duplicate" / "context.toml").read_text(encoding="utf-8")
    src.write_text(text.replace('"-5000.00"', '"-4000.00"'), encoding="utf-8")
    with pytest.raises(ValueError):
        load_context(src)


def test_documents_loaded(scenario_b):
    assert [d.doc_id for d in scenario_b.documents] == ["D001", "D002", "D003"]
    assert scenario_b.documents[1].doc_type == "payment_confirmation"


pytestmark = pytest.mark.integration
