"""Ledger, statements, reconciliation and ingestion edge cases."""

from decimal import Decimal

import pytest

from ledger_wizard.accounting.evidence import amounts_in
from ledger_wizard.accounting.ledger import post, trial_balance
from ledger_wizard.accounting.statements import balance_sheet, bank_reconciliation, profit_and_loss
from ledger_wizard.domain import BankBalanceClaim, JournalEntry


def entry(dr_acc, cr_acc, amount, date="2026-02-10", dr_amount=None):
    return JournalEntry.model_validate(
        {
            "entry_id": "X",
            "date": date,
            "description": "",
            "event_type": "supplier_invoice",
            "document_ref": "R",
            "evidence": [],
            "lines": [
                {"account": dr_acc, "side": "debit", "amount": dr_amount or amount},
                {"account": cr_acc, "side": "credit", "amount": amount, "counterparty": "C"},
            ],
        }
    )


def test_post_refuses_unbalanced():
    with pytest.raises(ValueError):
        post({}, [entry("6100", "2000", "100.00", dr_amount="90.00")])


def test_post_as_of_date():
    e = entry("6100", "2000", "100.00", date="2026-03-15")
    assert post({}, [e], as_of=e.date.replace(day=14)) == {}


def test_statements_basic_identities(books):
    ctx = books.context
    bal = post(ctx.opening_balances, [entry("6100", "2000", "250.00"), entry("1100", "4000", "400.00")])
    tb = trial_balance(ctx, bal)
    assert tb.balanced and tb.total_debit == Decimal("5650.00")
    pnl = profit_and_loss(ctx, bal)
    assert pnl.net_income == Decimal("150.00")
    bs = balance_sheet(ctx, bal)
    assert bs.balanced and bs.total_liabilities == Decimal("250.00")
    assert bs.equity[-1].name == "Current period result" and bs.equity[-1].amount == Decimal("150.00")


def test_trial_balance_rejects_unknown_account(books):
    with pytest.raises(ValueError):
        trial_balance(books.context, {"7777": Decimal("1")})


def test_reconciliation_unverified_claims(books):
    ctx, docs = books.context, books.documents
    fake = BankBalanceClaim.model_validate(
        {
            "account": "1000",
            "date": "2026-02-28",
            "balance": "4500.00",
            "evidence": {"doc_id": "D003", "quote": "Closing balance 2026-02-28: 4,000.00"},
        }
    )
    (rec,) = bank_reconciliation(ctx, [fake], [], docs)
    assert rec.status == "unverified" and rec.difference is None


def test_amount_detection():
    assert amounts_in("Paid -1,200.00 on 2026-02-20") == {Decimal("1200")}  # the date is not money


pytestmark = pytest.mark.unit
