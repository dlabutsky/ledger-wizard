"""Deterministic validation rules, using in-memory test books (no files)."""

import pytest
from pydantic import ValidationError

from ledger_wizard.accounting.validation import eligible_entries, validate
from ledger_wizard.domain import Proposal, SourceDocument

INVOICE_QUOTE = {"doc_id": "D001", "quote": "Total due: EUR 1,000.00"}
BANK_QUOTE = {"doc_id": "D003", "quote": "2026-02-25 TRX-40877 SEPA transfer Keller Consulting PO-88213 -1,000.00"}


def invoice(**kw):
    e = {
        "entry_id": "E1",
        "date": "2026-02-10",
        "description": "Keller invoice",
        "event_type": "supplier_invoice",
        "document_ref": "KC-2026-031",
        "lines": [
            {"account": "6100", "side": "debit", "amount": "1000.00"},
            {"account": "2000", "side": "credit", "amount": "1000.00", "counterparty": "Keller Consulting"},
        ],
        "evidence": [INVOICE_QUOTE],
    }
    return e | kw


def payment(amount="1000.00", **kw):
    e = {
        "entry_id": "E2",
        "date": "2026-02-25",
        "description": "Keller payment",
        "event_type": "supplier_payment",
        "document_ref": "KC-2026-031",
        "lines": [
            {"account": "2000", "side": "debit", "amount": amount, "counterparty": "Keller Consulting"},
            {"account": "1000", "side": "credit", "amount": amount},
        ],
        "evidence": [BANK_QUOTE],
    }
    return e | kw


def check(scenario, *entries, issues=(), docs=None):
    proposal = Proposal.model_validate({"entries": list(entries), "issues": list(issues)})
    report = validate(proposal, scenario.context, docs or scenario.documents)
    return report, {a.entry_id: a for a in report.assessments}


def categories(assessment):
    return {f.category for f in assessment.findings}


def test_valid_pair(books):
    _, a = check(books, invoice(), payment())
    assert a["E1"].status == "validated" and a["E2"].status == "validated"


def test_unbalanced_rejected(books):
    e = invoice()
    e["lines"][1]["amount"] = "900.00"
    _, a = check(books, e)
    assert a["E1"].status == "rejected" and "arithmetic" in categories(a["E1"])


@pytest.mark.parametrize("amount", ["-1000.00", "0", "1000.001"])
def test_invalid_amounts_rejected(books, amount):
    e = invoice()
    for ln in e["lines"]:
        ln["amount"] = amount
    _, a = check(books, e)
    assert a["E1"].status == "rejected" and "arithmetic" in categories(a["E1"])


@pytest.mark.parametrize("amount", ["1E+15", "1E+27", "1E+40", "999999999999999999999999999999.99"])
def test_excessive_amounts_are_findings_not_decimal_exceptions(books, amount):
    """Audit C1: amounts beyond the decimal context raised InvalidOperation inside validate()."""
    e = invoice()
    for ln in e["lines"]:
        ln["amount"] = amount
    _, a = check(books, e)
    assert a["E1"].status == "rejected"
    assert any("supported maximum" in f.message for f in a["E1"].findings)


def test_the_largest_supported_amount_still_validates(books):
    e = invoice()
    for ln in e["lines"]:
        ln["amount"] = "999999999999999.99"
    _, a = check(books, e)
    assert not any("supported maximum" in f.message for f in a["E1"].findings)


def test_non_numeric_amount_fails_parsing():
    e = invoice()
    e["lines"][0]["amount"] = "one thousand"
    with pytest.raises(ValidationError):
        Proposal.model_validate({"entries": [e]})


def test_unknown_account_rejected(books):
    e = invoice()
    e["lines"][0]["account"] = "9999"
    _, a = check(books, e)
    assert "account" in categories(a["E1"]) and a["E1"].status == "rejected"


def test_out_of_period_and_currency(books):
    _, a = check(books, invoice(date="2026-04-02", currency="USD"))
    assert {"period", "currency"} <= categories(a["E1"])


def test_balanced_but_wrong_account_class_rejected(books):
    """Debit Equipment / credit AP balances, but policy forbids it for a services invoice."""
    e = invoice()
    e["lines"][0]["account"] = "1500"
    _, a = check(books, e)
    assert a["E1"].status == "rejected" and "policy" in categories(a["E1"])


def test_invented_fee_line_rejected_by_policy(books):
    """Splitting a 1,200 payment into 1,000 AP + 200 expense is not allowed for a payment."""
    e = payment(amount="1200.00")
    e["lines"] = [
        {"account": "2000", "side": "debit", "amount": "1000.00", "counterparty": "Keller Consulting"},
        {"account": "6100", "side": "debit", "amount": "200.00"},
        {"account": "1000", "side": "credit", "amount": "1200.00"},
    ]
    _, a = check(books, invoice(), e)
    assert a["E2"].status == "rejected" and "policy" in categories(a["E2"])


def test_missing_counterparty_on_control_account(books):
    e = invoice()
    e["lines"][1]["counterparty"] = None
    _, a = check(books, e)
    assert a["E1"].status == "rejected"


def test_unknown_document_and_missing_evidence(books):
    _, a = check(books, invoice(evidence=[{"doc_id": "D999", "quote": "Total due: EUR 1,000.00"}]))
    assert a["E1"].status == "rejected"
    _, a = check(books, invoice(evidence=[]))
    assert a["E1"].status == "rejected"


def test_fabricated_quote_rejected(books):
    _, a = check(books, invoice(evidence=[{"doc_id": "D001", "quote": "Total due: EUR 1,100.00"}]))
    assert a["E1"].status == "rejected" and "evidence" in categories(a["E1"])


def test_quote_matching_ignores_whitespace_and_case(books):
    _, a = check(books, invoice(evidence=[{"doc_id": "D001", "quote": "TOTAL DUE:   EUR\n1,000.00"}]))
    assert a["E1"].status == "validated"


def test_irrelevant_evidence_needs_review(books):
    """Existing doc, verbatim quote, but nothing in it supports the amount."""
    _, a = check(books, invoice(evidence=[{"doc_id": "D001", "quote": "Strategy consulting workshop"}]))
    assert a["E1"].status == "needs_review" and "evidence" in categories(a["E1"])


def test_same_bank_line_twice_needs_review(books):
    second = payment(entry_id="E3", payment_ref="PO-other", date="2026-02-26")
    _, a = check(books, invoice(), payment(payment_ref="PO-88213"), second)
    assert "duplicate" in categories(a["E2"]) and "duplicate" in categories(a["E3"])
    assert a["E2"].status == a["E3"].status == "needs_review"


def test_same_payment_ref_needs_review(books):
    p1 = payment(
        amount="500.00", payment_ref="PO-88213", evidence=[{"doc_id": "D002", "quote": "Payment order: PO-88213"}]
    )
    p2 = payment(
        amount="500.00",
        entry_id="E3",
        payment_ref="PO-88213",
        date="2026-02-26",
        evidence=[{"doc_id": "D002", "quote": "Remittance info: Invoice KC-2026-031"}],
    )
    _, a = check(books, invoice(), p1, p2)
    assert "duplicate" in categories(a["E2"]) and "duplicate" in categories(a["E3"])


PARTIALS_STATEMENT = """BANK STATEMENT
2026-02-20  TRX-1  Keller Consulting KC-2026-031 partial  -400.00
2026-02-27  TRX-2  Keller Consulting KC-2026-031 balance  -600.00
2026-02-27  TRX-3  Card payment office supplies            -45.00
"""


def test_partial_payments_from_one_statement_are_fine(books):
    docs = books.documents + [SourceDocument(doc_id="D010", filename="x.txt", text=PARTIALS_STATEMENT)]
    p1 = payment(
        amount="400.00",
        date="2026-02-20",
        payment_ref="TRX-1",
        evidence=[{"doc_id": "D010", "quote": "TRX-1 Keller Consulting KC-2026-031 partial -400.00"}],
    )
    p2 = payment(
        amount="600.00",
        entry_id="E3",
        date="2026-02-27",
        payment_ref="TRX-2",
        evidence=[{"doc_id": "D010", "quote": "TRX-2 Keller Consulting KC-2026-031 balance -600.00"}],
    )
    _, a = check(books, invoice(), p1, p2, docs=docs)
    assert [a[k].status for k in ("E1", "E2", "E3")] == ["validated"] * 3


def test_overpayment_and_unknown_open_item_need_review(books):
    docs = books.documents + [
        SourceDocument(doc_id="D010", filename="x.txt", text=PARTIALS_STATEMENT),
        SourceDocument(doc_id="D011", filename="y.txt", text="Invoice KC-2026-031. Total due: EUR 900.00"),
    ]
    p1 = payment(
        amount="400.00",
        date="2026-02-20",
        payment_ref="TRX-1",
        evidence=[{"doc_id": "D010", "quote": "TRX-1 Keller Consulting KC-2026-031 partial -400.00"}],
    )
    p2 = payment(
        amount="600.00",
        entry_id="E3",
        date="2026-02-27",
        payment_ref="TRX-2",
        evidence=[{"doc_id": "D010", "quote": "TRX-2 Keller Consulting KC-2026-031 balance -600.00"}],
    )
    p3 = payment(
        amount="45.00",
        entry_id="E4",
        date="2026-02-27",
        payment_ref="TRX-3",
        evidence=[{"doc_id": "D010", "quote": "TRX-3 Card payment office supplies -45.00"}],
    )
    _, a = check(
        books,
        invoice(
            lines=[
                {"account": "6100", "side": "debit", "amount": "900.00"},
                {"account": "2000", "side": "credit", "amount": "900.00", "counterparty": "Keller Consulting"},
            ],
            evidence=[{"doc_id": "D011", "quote": "Total due: EUR 900.00"}],
        ),
        p1,
        p2,
        p3,
        docs=docs,
    )
    assert a["E1"].status == "validated"
    assert a["E2"].status == "validated"
    assert "open_item" in categories(a["E3"])  # 600 > remaining 500
    assert "open_item" in categories(a["E4"])  # settles KC-2026-031 a 3rd time / unexplained


def test_agent_flags_only_downgrade(books):
    issue = {"kind": "contradiction", "description": "unclear", "doc_ids": ["D001"], "entry_ids": ["E1"]}
    _, a = check(books, invoice(), issues=[issue])
    assert a["E1"].status == "needs_review"
    _, a = check(books, invoice(confidence="low"))
    assert a["E1"].status == "needs_review"


def test_doc_level_issue_does_not_downgrade_entries(books):
    """An issue without entry_ids is reported at proposal level and leaves supported entries validated."""
    issue = {"kind": "contradiction", "description": "payment differs", "doc_ids": ["D001", "D002"], "entry_ids": []}
    _, a = check(books, invoice(), issues=[issue])
    assert a["E1"].status == "validated" and a["E1"].findings == []


def bank_claim_proposal(account):
    claim = {
        "account": account,
        "date": "2026-02-28",
        "balance": "4000.00",
        "evidence": {"doc_id": "D003", "quote": "Closing balance 2026-02-28: 4,000.00"},
    }
    return Proposal.model_validate({"entries": [invoice()], "bank_balances": [claim]})


@pytest.mark.parametrize("account", ["Alpine Bank business current account (EUR)", "1000 Bank", "bank", "9999", "2000"])
def test_bank_claim_account_must_be_exact_bank_code(books, account):
    report = validate(bank_claim_proposal(account), books.context, books.documents)
    (finding,) = report.general
    assert (finding.severity, finding.category, finding.entry_id) == ("error", "bank_balance", None)
    assert f'"{account}" is not the code of a bank account' in finding.message
    assert finding.message.endswith('Bank account codes: "1000" (Bank)')
    assert report.has_errors and report.assessments[0].status == "validated"  # entries are judged separately


def test_bank_claim_with_exact_code_passes_and_no_bank_accounts_is_named(books):
    assert validate(bank_claim_proposal("1000"), books.context, books.documents).general == []
    ctx = books.context.model_copy(update={"accounts": [a for a in books.context.accounts if a.control != "bank"]})
    (finding,) = validate(bank_claim_proposal("1000"), ctx, books.documents).general
    assert finding.message.endswith("Bank account codes: none")


def test_model_cannot_supply_status():
    with pytest.raises(ValidationError):
        Proposal.model_validate({"entries": [invoice(status="approved")]})


def test_eligible_entries_excludes_review_unless_human_approved(books):
    proposal = Proposal.model_validate({"entries": [invoice(), payment(amount="1200.00")]})
    report = validate(proposal, books.context, books.documents)
    assert [e.entry_id for e in eligible_entries(proposal, report)] == ["E1"]
    assert [e.entry_id for e in eligible_entries(proposal, report, frozenset({"E2"}))] == ["E1", "E2"]


pytestmark = pytest.mark.unit
