"""Unit tests: ledger, statements, bank reconciliation and validation branches (in-memory data)."""

import datetime as dt
from decimal import Decimal

import pytest
from conftest import bank_claim, invoice_entry, make_context, payment_entry, simple_entry

from ledger_wizard.accounting.evidence import normalize
from ledger_wizard.accounting.ledger import general_ledger, post, signed, trial_balance
from ledger_wizard.accounting.statements import (
    balance_sheet,
    bank_reconciliation,
    profit_and_loss,
    statement_closing_balance,
)
from ledger_wizard.accounting.validation import validate
from ledger_wizard.domain import Account, AccountType, BankBalanceClaim, Proposal, SourceDocument

pytestmark = pytest.mark.unit


def check(books, *entries, issues=()):
    report = validate(
        Proposal.model_validate({"entries": list(entries), "issues": list(issues)}), books.context, books.documents
    )
    return report, {a.entry_id: a for a in report.assessments}


def messages(assessment, category):
    return [f.message for f in assessment.findings if f.category == category]


# -------------------------------------------------------------------------- ledger


@pytest.mark.parametrize("side, expected", [("debit", Decimal("5")), ("credit", Decimal("-5"))])
def test_signed(side, expected):
    assert signed(side, Decimal("5")) == expected


def test_post_accumulates_on_opening_balances():
    bal = post({"1000": Decimal("10")}, [simple_entry("1000", "3000", "5.00"), simple_entry("1000", "3000", "1.50")])
    assert bal == {"1000": Decimal("16.50"), "3000": Decimal("-6.50")}


def test_general_ledger_running_balances_and_omissions():
    ctx = make_context()
    late = simple_entry("6100", "2000", "100.00", date="2026-03-01", entry_id="B")
    early = simple_entry("6100", "2000", "40.00", date="2026-02-01", entry_id="A")
    gl = {a.code: a for a in general_ledger(ctx, [late, early])}
    assert set(gl) == {"1000", "2000", "3000", "6100"}  # untouched accounts with no opening are omitted
    exp = gl["6100"]
    assert [r.entry_id for r in exp.rows] == ["A", "B"]
    assert [r.balance for r in exp.rows] == [Decimal("40.00"), Decimal("140.00")]
    assert exp.rows[0].debit == Decimal("40.00") and exp.rows[0].credit == 0
    ap = gl["2000"]
    assert ap.rows[1].credit == Decimal("100.00") and ap.closing == Decimal("-140.00")
    assert gl["1000"].rows == [] and gl["1000"].opening == gl["1000"].closing == Decimal("5000.00")


def test_trial_balance_columns_and_unbalanced_flag():
    ctx = make_context()
    tb = trial_balance(ctx, {"1000": Decimal("10"), "2000": Decimal("-4"), "4000": Decimal("0")})
    assert [(r.code, r.debit, r.credit) for r in tb.rows] == [("1000", Decimal("10"), 0), ("2000", 0, Decimal("4"))]
    assert not tb.balanced


# ---------------------------------------------------------------------- statements


def test_pnl_and_balance_sheet_with_loss():
    ctx = make_context()
    bal = post(ctx.opening_balances, [simple_entry("6100", "2000", "300.00")])
    pnl = profit_and_loss(ctx, bal)
    assert pnl.revenue == [] and pnl.total_revenue == 0 and pnl.net_income == Decimal("-300.00")
    bs = balance_sheet(ctx, bal)
    assert bs.total_assets == Decimal("5000.00") and bs.total_liabilities == Decimal("300.00")
    assert bs.equity[-1].amount == Decimal("-300.00") and bs.balanced


def test_balance_sheet_detects_imbalance():
    bs = balance_sheet(make_context(), {"1000": Decimal("10")})
    assert not bs.balanced


def doc(text, doc_id="D003", doc_type="bank_statement"):
    return SourceDocument(doc_id=doc_id, filename="f", doc_type=doc_type, text=text)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Closing balance 2026-02-28: 4,000.00", (dt.date(2026, 2, 28), Decimal("4000.00"))),
        ("CLOSING  BALANCE 2026-02-28 : -12.50", (dt.date(2026, 2, 28), Decimal("-12.50"))),
        ("Opening balance 2026-02-01: 5,000.00", None),
        ("Closing balance 2026-02-28: 1.00\nClosing balance 2026-02-28: 2.00", None),
    ],
)
def test_statement_closing_balance(text, expected):
    found = statement_closing_balance(doc(text))
    assert (found and (found.date, found.amount)) == expected or (found is None and expected is None)


def claim(**kw):
    return BankBalanceClaim.model_validate(bank_claim(**kw))


@pytest.mark.parametrize(
    "bad_claim, note",
    [
        ({"account": "6100"}, "not a bank account code"),
        ({"account": "9999"}, "not a bank account code"),
        ({"doc_id": "D404"}, "unknown document"),
        ({"doc_id": "D001"}, "no unambiguous closing balance"),
        ({"quote": "Opening balance 2026-02-01: 5,000.00"}, "not the statement's closing balance line"),
        ({"quote": "not in the document at all"}, "not the statement's closing balance line"),
        ({"balance": "4500.00"}, "does not match"),
        ({"date": "2026-02-27"}, "does not match"),
    ],
)
def test_unverified_claims(books, bad_claim, note):
    raw = bank_claim()
    raw["evidence"]["doc_id"] = bad_claim.pop("doc_id", "D003")
    raw["evidence"]["quote"] = bad_claim.pop("quote", raw["evidence"]["quote"])
    raw.update(bad_claim)
    (rec,) = [
        r
        for r in bank_reconciliation(books.context, [BankBalanceClaim.model_validate(raw)], [], books.documents)
        if r.status == "unverified"
    ]
    assert note in rec.note and rec.difference is None


def test_reconciled_and_unreconciled(books):
    payment = simple_entry("2000", "1000", "1000.00", date="2026-02-25")
    (ok,) = bank_reconciliation(books.context, [claim()], [payment], books.documents)
    assert (ok.status, ok.difference, ok.doc_id) == ("reconciled", Decimal("0.00"), "D003")
    (gap,) = bank_reconciliation(books.context, [claim()], [], books.documents)
    assert gap.status == "unreconciled" and gap.difference == Decimal("-1000.00")


def test_statements_without_claims_are_unavailable(books):
    extra = doc("Statement without balance line", doc_id="D009", doc_type=None)
    text_only = doc("Closing balance 2026-03-31: 7.00", doc_id="D010", doc_type="email")
    recs = bank_reconciliation(books.context, [], [], books.documents + [extra, text_only])
    by_doc = {r.doc_id: r for r in recs}
    assert set(by_doc) == {"D003", "D010"}  # D001/D002/D009 are not bank statements
    assert by_doc["D003"].status == "unavailable" and by_doc["D003"].date == dt.date(2026, 2, 28)
    assert by_doc["D003"].ledger_balance == Decimal("5000.00") and by_doc["D003"].statement_balance is None


def test_unavailable_statement_without_closing_uses_period_end_and_ambiguous_account():
    ctx = make_context()
    ctx.accounts.append(Account(code="1010", name="Bank 2", type=AccountType.ASSET, control="bank"))
    (rec,) = bank_reconciliation(ctx, [], [], [doc("no closing line here")])
    assert rec.date == ctx.period_end and rec.account == "?"
    assert rec.ledger_balance is None  # ambiguous account: no ledger balance, not a misleading 0


@pytest.mark.parametrize(
    "account", ["Alpine Bank business current account (EUR)", "1000 Business current account (EUR)", "6100"]
)
def test_unverified_claim_on_invalid_account_has_no_ledger_balance(books, account):
    """Live-run regression: a descriptive account name used to show a provisional ledger balance of 0."""
    raw = bank_claim() | {"account": account}
    (rec,) = bank_reconciliation(books.context, [BankBalanceClaim.model_validate(raw)], [], books.documents)
    assert rec.status == "unverified" and rec.statement_balance == Decimal("4000.00")
    assert rec.ledger_balance is None and rec.difference is None
    assert rec.note == f'"{account}" is not a bank account code; ledger balance unknown'


def test_unverified_claim_on_valid_account_keeps_real_ledger_balance(books):
    (rec,) = bank_reconciliation(books.context, [claim(balance="1.00")], [], books.documents)
    assert rec.status == "unverified" and rec.ledger_balance == Decimal("5000.00")


def test_unverified_claim_covers_its_statement(books):
    recs = bank_reconciliation(books.context, [claim(balance="1.00")], [], books.documents)
    assert [r.status for r in recs] == ["unverified"]


# ---------------------------------------------------------------------- validation


def test_duplicate_entry_ids_rejected(books):
    report, _ = check(books, invoice_entry(), invoice_entry())
    assert all(a.status == "rejected" for a in report.assessments)
    assert "duplicate entry_id E1" in report.assessments[0].findings[0].message


def test_single_line_entry_rejected(books):
    _, a = check(books, invoice_entry(lines=[{"account": "6100", "side": "debit", "amount": "1.00"}]))
    assert "an entry needs at least two lines" in messages(a["E1"], "structure")


def test_unknown_event_type_rejected_without_line_policy_checks(books):
    _, a = check(books, invoice_entry(event_type="gift"))
    assert a["E1"].status == "rejected"
    assert len(messages(a["E1"], "policy")) == 1 and "unknown event_type 'gift'" in messages(a["E1"], "policy")[0]


def test_too_short_quote_needs_review(books):
    _, a = check(books, invoice_entry(evidence=[{"doc_id": "D001", "quote": "1,000.00"}]))
    assert a["E1"].status == "needs_review" and "too short" in messages(a["E1"], "evidence")[0]


OTHER_LINE = [{"doc_id": "D001", "quote": "Strategy consulting workshop (2 days) 1,000.00"}]


@pytest.mark.parametrize(
    "second, reason",
    [
        (invoice_entry(entry_id="E9"), "both cite the same transaction text in D001"),
        (invoice_entry(entry_id="E9", evidence=OTHER_LINE, date="2026-02-11"), "same document_ref"),
        (
            invoice_entry(entry_id="E9", evidence=OTHER_LINE, document_ref="KC-OTHER"),
            "same counterparty, amount and date",
        ),
    ],
)
def test_duplicate_recognitions_need_review(books, second, reason):
    _, a = check(books, invoice_entry(), second)
    assert any(reason in m for m in messages(a["E1"], "duplicate"))
    assert any(reason in m for m in messages(a["E9"], "duplicate"))


def test_different_event_types_are_never_duplicates(books):
    _, a = check(books, invoice_entry(), payment_entry())
    assert not messages(a["E2"], "duplicate")


@pytest.mark.parametrize(
    "entries, message",
    [
        ([payment_entry(date="2026-02-05"), invoice_entry()], "dated before recognition E1"),
        ([invoice_entry(confidence="low"), payment_entry()], "recognition E1 of KC-2026-031 is not eligible"),
        ([payment_entry()], "no open item KC-2026-031 for Keller Consulting"),
    ],
)
def test_settlement_open_item_messages(books, entries, message):
    _, a = check(books, *entries)
    assert a["E2"].status == "needs_review"
    assert any(message in m for m in messages(a["E2"], "open_item"))


def test_rejected_recognition_is_ignored_by_open_items(books):
    _, a = check(books, invoice_entry(currency="USD"), payment_entry())
    assert a["E1"].status == "rejected"
    assert any("no open item" in m for m in messages(a["E2"], "open_item"))


def test_issue_references_to_unknown_entries_and_documents_are_warnings(books):
    issue = {"kind": "other", "description": "x", "doc_ids": ["D001", "D404"], "entry_ids": ["E1", "E404"]}
    report, a = check(books, invoice_entry(), issues=[issue])
    assert [f.message for f in report.general] == [
        "issue references unknown entry E404",
        "issue references unknown document D404",
    ]
    assert a["E1"].status == "needs_review"


# ------------------------------------------------- FinBalance statement format (format 2)

FB_USD = """BANK STATEMENT
From
Clinic Ltd
Date: 2025-03-31
Account Summary
Statement Currency: USD
Opening Balance: $36,015.09
Closing Balance: $36,015.09
"""


def fb(text):
    return doc(text)


@pytest.mark.parametrize(
    "text, expected",
    [
        (FB_USD, (dt.date(2025, 3, 31), Decimal("36015.09"), "USD")),
        (
            FB_USD.replace("Date: 2025-03-31", "Document Date: 31/03/2025").replace("USD", "GBP").replace("$", "GBP "),
            (dt.date(2025, 3, 31), Decimal("36015.09"), "GBP"),
        ),
        (
            FB_USD.replace("Closing Balance: $", "Closing Balance: -$"),
            (dt.date(2025, 3, 31), Decimal("-36015.09"), "USD"),
        ),
        (
            FB_USD.replace("Closing Balance: $", "Closing Balance: $-"),
            (dt.date(2025, 3, 31), Decimal("-36015.09"), "USD"),
        ),
        (FB_USD.replace("Statement Currency: USD\n", ""), (dt.date(2025, 3, 31), Decimal("36015.09"), "USD")),
        (
            FB_USD.replace("Statement Currency: USD\n", "").replace("$", ""),
            (dt.date(2025, 3, 31), Decimal("36015.09"), None),
        ),
        (
            FB_USD.replace("Statement Currency: USD", "Statement Currency: EUR").replace("$", "EUR "),
            (dt.date(2025, 3, 31), Decimal("36015.09"), "EUR"),
        ),
    ],
)
def test_finbalance_closing_balance_format(text, expected):
    found = statement_closing_balance(fb(text))
    assert (found.date, found.amount, found.currency) == expected
    assert normalize(text)[found.start : found.end].startswith("closing balance:")  # evidence span = closing line


@pytest.mark.parametrize(
    "text",
    [
        FB_USD.replace("Date: 2025-03-31\n", ""),  # no date
        FB_USD + "Date: 2025-04-01\n",  # two header dates
        FB_USD.replace("2025-03-31", "2025-02-30"),  # invalid ISO date
        FB_USD.replace("Date: 2025-03-31", "Date: 31/02/2025"),  # invalid DD/MM date
        FB_USD.replace("Statement Currency: USD", "Statement Currency: GBP"),  # $ contradicts GBP
        FB_USD + "Statement Currency: GBP\n",  # two stated currencies
        FB_USD + "Closing Balance: $1.00\n",  # two closing balances
        FB_USD + "Closing balance 2025-03-31: 36,015.09\n",  # both formats present
        FB_USD.replace("Closing Balance: $36,015.09\n", ""),  # only an opening balance
    ],
)
def test_finbalance_closing_balance_rejects_ambiguity(text):
    assert statement_closing_balance(fb(text)) is None


def test_reconciliation_with_finbalance_statement():
    ctx = make_context(currency="USD", opening_balances={"1000": Decimal("36015.09"), "3000": Decimal("-36015.09")})
    docs = [fb(FB_USD)]
    good = claim(balance="36015.09", quote="Closing Balance: $36,015.09", date="2025-03-31")
    (rec,) = bank_reconciliation(ctx, [good], [], docs)
    assert (rec.status, rec.difference) == ("reconciled", Decimal("0.00"))
    opening = claim(balance="36015.09", quote="Opening Balance: $36,015.09", date="2025-03-31")
    (rec,) = bank_reconciliation(ctx, [opening], [], docs)
    assert rec.status == "unverified" and "closing balance line" in rec.note


def test_reconciliation_rejects_statement_in_other_currency(books):
    (rec,) = bank_reconciliation(
        books.context,
        [claim(balance="36015.09", quote="Closing Balance: $36,015.09", date="2025-03-31")],
        [],
        [fb(FB_USD)],
    )
    assert rec.status == "unverified" and "statement currency USD differs from reporting currency EUR" in rec.note


# Open items are keyed by control account as well: a receivable never satisfies a payable settlement (and vice versa).
AR_INVOICE = invoice_entry(
    event_type="customer_invoice",
    lines=[
        {"account": "1100", "side": "debit", "amount": "1000.00", "counterparty": "Keller Consulting"},
        {"account": "4000", "side": "credit", "amount": "1000.00"},
    ],
)


def customer_receipt(amount="1000.00", **kw):
    return payment_entry(
        amount,
        event_type="customer_payment",
        lines=[
            {"account": "1000", "side": "debit", "amount": amount},
            {"account": "1100", "side": "credit", "amount": amount, "counterparty": "Keller Consulting"},
        ],
        **kw,
    )


@pytest.mark.parametrize(
    "recognition, settlement",
    [
        (AR_INVOICE, payment_entry()),  # customer invoice + unrelated supplier payment, same counterparty and ref
        (invoice_entry(), customer_receipt()),  # supplier invoice + unrelated customer receipt
    ],
)
def test_a_settlement_never_uses_an_open_item_of_the_other_side(books, recognition, settlement):
    _, a = check(books, recognition, settlement)
    assert a["E1"].status == "validated" and a["E2"].status == "needs_review"
    assert any("no open item KC-2026-031 for Keller Consulting" in m for m in messages(a["E2"], "open_item"))


@pytest.mark.parametrize("recognition, settle", [(invoice_entry(), payment_entry), (AR_INVOICE, customer_receipt)])
def test_same_side_partial_and_full_settlements_still_pass(books, recognition, settle):
    _, a = check(books, recognition, settle())
    assert a["E2"].status == "validated"
    _, a = check(books, recognition, settle("400.00"))
    assert not messages(
        a["E2"], "open_item"
    )  # a partial settlement is fine (its quote shows 1,000.00: evidence review)
    _, a = check(books, recognition, settle("1200.00"))
    assert any("open amount of KC-2026-031 is 1000.00" in m for m in messages(a["E2"], "open_item"))
