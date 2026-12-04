"""Regression tests for the five issues found in the review of commit 33d18d0."""

import json
from decimal import Decimal

import pytest
from conftest import load_expected

from ledger_wizard.accounting.statements import bank_reconciliation
from ledger_wizard.accounting.validation import eligible_entries, validate
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import AgentRun, run_agent
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import BankBalanceClaim, Proposal, SourceDocument
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.workflow import build_result


def accepted_run(proposal):
    return AgentRun(mode="mock", model="x", termination="completed", accepted=True, proposal=proposal)


def claim(balance, quote, date="2026-02-28", doc_id="D003"):
    return BankBalanceClaim.model_validate(
        {"account": "1000", "date": date, "balance": balance, "evidence": {"doc_id": doc_id, "quote": quote}}
    )


# 1. No false COMPLETE --------------------------------------------------------------


def test_empty_proposal_with_open_issue_is_not_complete():
    p = Proposal.model_validate({"issues": [{"kind": "missing_info", "description": "unclear", "doc_ids": ["D001"]}]})
    r = build_result(load_scenario("b_duplicate"), accepted_run(p))
    assert r.ledger_status == "partial"
    assert any("unresolved issue" in n for n in r.notes)


def test_missing_bank_claim_is_not_complete():
    p, _ = load_expected("b_duplicate")
    p.bank_balances = []
    r = build_result(load_scenario("b_duplicate"), accepted_run(p))
    assert r.ledger_status == "partial"
    (rec,) = r.bank_reconciliation
    assert rec.status == "unavailable" and rec.doc_id == "D003"


def test_empty_proposal_without_events_can_be_complete():
    """A bundle with no accounting events (only a quote, no bank statement) is legitimately complete."""
    s = load_scenario("a_normal")
    s.documents = [d for d in s.documents if d.doc_id == "D005"]
    r = build_result(s, accepted_run(Proposal()))
    assert r.ledger_status == "complete" and r.bank_reconciliation == []
    assert any("No accounting events" in n for n in r.notes)


def test_empty_proposal_against_moving_bank_statement_is_not_complete():
    p = Proposal(bank_balances=[claim("4000.00", "Closing balance 2026-02-28: 4,000.00")])
    r = build_result(load_scenario("b_duplicate"), accepted_run(p))
    assert r.ledger_status == "partial" and r.bank_reconciliation[0].status == "unreconciled"


# 2. Settlement depends on an eligible recognition ----------------------------------


def test_low_confidence_invoice_blocks_its_payment():
    s = load_scenario("b_duplicate")
    p, _ = load_expected("b_duplicate")
    p.entries[0].confidence = "low"
    report = validate(p, s.context, s.documents)
    statuses = {a.entry_id: a.status for a in report.assessments}
    assert statuses == {"E1": "needs_review", "E2": "needs_review"}
    assert any("not eligible" in f.message for f in report.assessments[1].findings)
    assert eligible_entries(p, report) == []


def test_duplicate_invoice_review_blocks_payment():
    s = load_scenario("b_duplicate")
    p, _ = load_expected("b_duplicate")
    dup = p.entries[0].model_copy(update={"entry_id": "E1b"})
    p.entries.insert(1, dup)
    report = validate(p, s.context, s.documents)
    assert [a.status for a in report.assessments] == ["needs_review"] * 3


# 3. Bank reconciliation only against the verified closing balance ------------------


def _b_without_payment():
    s = load_scenario("b_duplicate")
    p, _ = load_expected("b_duplicate")
    p.entries = p.entries[:1]
    return s, p


def test_opening_balance_quote_is_not_a_closing_balance():
    s, p = _b_without_payment()
    p.bank_balances = [claim("5000.00", "Opening balance 2026-02-01: 5,000.00", date="2026-02-01")]
    r = build_result(s, accepted_run(p))
    assert r.bank_reconciliation[0].status == "unverified"
    assert r.ledger_status != "complete"


def test_claim_must_match_closing_amount_date_and_sign():
    s, p = _b_without_payment()
    line = "Closing balance 2026-02-28: 4,000.00"
    for bad in (claim("5000.00", line), claim("-4000.00", line), claim("4000.00", line, date="2026-02-27")):
        (rec,) = bank_reconciliation(s.context, [bad], p.entries, s.documents)
        assert rec.status == "unverified" and rec.difference is None


def test_unrelated_transaction_amount_is_not_a_closing_balance():
    s, p = _b_without_payment()
    bad = claim("1000.00", "SEPA transfer Keller Consulting PO-88213   -1,000.00")
    (rec,) = bank_reconciliation(s.context, [bad], p.entries, s.documents)
    assert rec.status == "unverified"


def test_ambiguous_or_missing_closing_line_is_unverified():
    s, p = _b_without_payment()
    two = "Closing balance 2026-02-28: 4,000.00\nClosing balance 2026-02-28: 4,100.00\n"
    docs = [SourceDocument(doc_id="D003", filename="x", doc_type="bank_statement", text=two)]
    (rec,) = bank_reconciliation(s.context, [claim("4000.00", "Closing balance 2026-02-28: 4,000.00")], [], docs)
    assert rec.status == "unverified"
    docs = [SourceDocument(doc_id="D003", filename="x", doc_type="bank_statement", text="no balance here")]
    (rec,) = bank_reconciliation(s.context, [], [], docs)
    assert rec.status == "unavailable"


# 4. Chronological open items -------------------------------------------------------


def test_payment_before_invoice_needs_review():
    s = load_scenario("b_duplicate")
    p, _ = load_expected("b_duplicate")
    p.entries[1].date = p.entries[0].date.replace(day=5)  # paid 5 Feb, invoice 10 Feb
    a = validate(p, s.context, s.documents).assessments
    assert a[0].status == "validated" and a[1].status == "needs_review"
    assert any("dated before recognition" in f.message for f in a[1].findings)


def test_payment_on_invoice_date_is_fine():
    s = load_scenario("b_duplicate")
    p, _ = load_expected("b_duplicate")
    p.entries[1].date = p.entries[0].date
    assert [x.status for x in validate(p, s.context, s.documents).assessments] == ["validated"] * 2


# 5. Accepted proposal cannot be overwritten ----------------------------------------


def test_second_submit_in_same_response_cannot_overwrite_accepted():
    s = load_scenario("b_duplicate")
    good, _ = load_expected("b_duplicate")
    good_raw = json.loads(good.model_dump_json())
    bad_raw = json.loads(good.model_dump_json())
    bad_raw["entries"][0]["lines"][0]["amount"] = "1.00"
    client = ScriptedClient(
        [
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "submit_proposal", "input": good_raw},
                    {"type": "tool_use", "id": "t2", "name": "submit_proposal", "input": bad_raw},
                ],
            }
        ]
    )
    run = run_agent(client, Toolbox(s.context, s.documents), Settings(), mode="mock")
    assert run.termination == "completed" and run.accepted and run.submit_rejections == 0
    assert run.proposal.entries[0].lines[0].amount == Decimal("1000.00")
    assert run.tool_calls[1].output.startswith("not executed")
    assert build_result(s, run).ledger_status == "complete"


def test_toolbox_refuses_submission_after_acceptance():
    s = load_scenario("b_duplicate")
    good, _ = load_expected("b_duplicate")
    tb = Toolbox(s.context, s.documents)
    assert tb.execute("submit_proposal", json.loads(good.model_dump_json())).accepted
    assert tb.execute("submit_proposal", {"entries": []}).is_error
    assert tb.accepted_proposal.entries and tb.last_proposal is tb.accepted_proposal


pytestmark = pytest.mark.integration
