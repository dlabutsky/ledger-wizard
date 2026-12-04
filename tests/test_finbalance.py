"""Integration: imported FinBalance records (data/scenarios/fb_*) against FinBalance gold answers.

Gold answers live only in tests/expected/finbalance/. Mock runs are scripted;
they verify ingestion and compatibility with our engine, not model reasoning.
"""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from ledger_wizard.accounting.ledger import post
from ledger_wizard.accounting.statements import balance_sheet
from ledger_wizard.config import Settings
from ledger_wizard.domain import JournalEntry
from ledger_wizard.finbalance import DOC_FIELDS, GOLD_FIELDS
from ledger_wizard.ingestion import FINBALANCE_INPUT, SCENARIOS_DIR, list_scenarios, load_scenario
from ledger_wizard.workflow import run_scenario

pytestmark = pytest.mark.integration

GOLD_DIR = Path(__file__).parent / "expected" / "finbalance"
RECORDS = ["COV_HEA_M1_0060", "COV_PRO_M1_0075", "COV_PRO_Q1_0080"]


def scenario_name(record_id):
    return "fb_" + record_id.lower()


def gold(record_id):
    return json.loads((GOLD_DIR / f"{record_id}.json").read_text(encoding="utf-8"))


def gold_balance_by_name(bs):
    """FinBalance BS closes the period result into Retained Earnings; we show it as a separate line."""
    out = {**bs["assets"], **bs["liabilities"], **bs["equity"]}
    out.pop("Retained Earnings", None)
    return {k: Decimal(str(v)) for k, v in out.items()}


def test_imported_scenarios_are_listed_next_to_native_ones():
    assert {scenario_name(r) for r in RECORDS} | {"a_normal", "b_duplicate", "c_inconsistent"} <= set(list_scenarios())


@pytest.mark.parametrize("record_id", RECORDS)
def test_runtime_inputs_contain_no_gold_or_hidden_fields(record_id):
    raw = json.loads((SCENARIOS_DIR / scenario_name(record_id) / FINBALANCE_INPUT).read_text(encoding="utf-8"))
    assert not set(GOLD_FIELDS) & set(raw) and "metadata" not in raw
    assert all(set(d) == set(DOC_FIELDS) for d in raw["documents"])
    assert raw["record_id"] == record_id
    assert "expected" not in json.dumps(raw).lower()


@pytest.mark.parametrize("record_id", RECORDS)
def test_gold_postings_replay_to_gold_balance_sheet(record_id):
    """Our deterministic engine, fed FinBalance's own gold postings, reproduces its balance sheet."""
    s = load_scenario(scenario_name(record_id))
    g = gold(record_id)
    code = {a.name: a.code for a in s.context.accounts}
    entries = [
        JournalEntry.model_validate(
            {
                "entry_id": f"G{i}",
                "date": p["posting_date"],
                "description": p["label"],
                "event_type": "x",
                "document_ref": "x",
                "currency": s.context.currency,
                "evidence": [],
                "lines": [
                    {"account": code[p["debit_account"]], "side": "debit", "amount": str(p["amount"])},
                    {"account": code[p["credit_account"]], "side": "credit", "amount": str(p["amount"])},
                ],
            }
        )
        for i, p in enumerate(g["expected_entries"])
    ]
    bs = balance_sheet(s.context, post(s.context.opening_balances, entries))
    ours = {x.name: x.amount for x in bs.assets + bs.liabilities + bs.equity if x.name != "Current period result"}
    assert ours == gold_balance_by_name(g["expected_balance_sheet"])
    exp = g["expected_balance_sheet"]
    assert bs.equity[-1].amount == Decimal(str(exp["equity"]["Retained Earnings"]))
    assert (bs.total_assets, bs.total_liabilities, bs.total_equity) == tuple(
        Decimal(str(exp[k])) for k in ("total_assets", "total_liabilities", "total_equity")
    )


def entry_key(debit, credit, amount, date, doc_refs):
    return (debit, credit, Decimal(str(amount)), str(date), tuple(sorted(doc_refs)))


@pytest.mark.parametrize("record_id", RECORDS)
def test_mock_run_end_to_end(record_id):
    s = load_scenario(scenario_name(record_id))
    r = run_scenario(scenario_name(record_id), Settings(mode="mock"))
    g = gold(record_id)
    assert r.run.termination == "completed"
    assert [a.status.value for a in r.report.assessments] == ["validated"] * len(g["expected_entries"])

    # Entry by entry against FinBalance gold: debit, credit, amount, posting date, document refs.
    name = {a.code: a.name for a in s.context.accounts}
    ours = []
    for e in r.run.proposal.entries:
        (dr,) = [ln for ln in e.lines if ln.side == "debit"]
        (cr,) = [ln for ln in e.lines if ln.side == "credit"]
        assert dr.amount == cr.amount
        ours.append(entry_key(name[dr.account], name[cr.account], dr.amount, e.date, {ev.doc_id for ev in e.evidence}))
    expected = [
        entry_key(p["debit_account"], p["credit_account"], p["amount"], p["posting_date"], p["doc_refs"])
        for p in g["expected_entries"]
    ]
    assert sorted(ours) == sorted(expected)

    exp = g["expected_balance_sheet"]
    assert r.balance_sheet.total_assets == Decimal(str(exp["total_assets"]))
    assert r.balance_sheet.total_equity == Decimal(str(exp["total_equity"]))
    (rec,) = r.bank_reconciliation
    assert (rec.status, rec.difference, rec.doc_id) == ("reconciled", Decimal("0.00"), s.documents[-1].doc_id)
    assert rec.statement_balance == Decimal(str(exp["assets"]["Cash"]))
    assert r.ledger_status == "complete"
