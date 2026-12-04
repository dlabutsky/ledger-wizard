"""Regression tests reproducing failure patterns seen in the first real Haiku runs of scenarios A, B and C.

1. Bank balance claims named the bank account by a description instead of its code. The claim was
   accepted at submission and only failed later in reconciliation, showing a ledger balance of 0.
2. Scenario A: a normal outstanding receivable was reported as a missing_info issue on correct entries.
3. Scenario C: the payment contradiction was linked to the independently supported invoice entry.

The deterministic guardrails stay as they are (issues on entries still downgrade them); these tests pin
both the guard and the correct outcome when the model follows the clarified instructions.
"""

import copy
import json
from decimal import Decimal

import pytest
from conftest import load_expected

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import AgentRun, run_agent
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import Proposal
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.workflow import build_result

pytestmark = pytest.mark.integration

LIVE_ACCOUNT_NAMES = ["Alpine Bank business current account (EUR)", "1000 Business current account (EUR)"]


def gold_raw(name: str) -> dict:
    proposal, _ = load_expected(name)
    return json.loads(proposal.model_dump_json())


def accepted(raw: dict) -> AgentRun:
    return AgentRun(
        mode="mock", model="x", termination="completed", accepted=True, proposal=Proposal.model_validate(raw)
    )


def submit(raw: dict, id: str) -> dict:
    return {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": id, "name": "submit_proposal", "input": raw}],
    }


# 1. Bank balance claim account identifiers ---------------------------------------------


@pytest.mark.parametrize("scenario", ["a_normal", "b_duplicate", "c_inconsistent"])
@pytest.mark.parametrize("account", LIVE_ACCOUNT_NAMES)
def test_descriptive_bank_account_is_rejected_at_submission_and_corrected(scenario, account):
    s = load_scenario(scenario)
    good = gold_raw(scenario)
    bad = copy.deepcopy(good)
    bad["bank_balances"][0]["account"] = account  # correct amount, date and quote; only the identifier is wrong
    client = ScriptedClient([submit(bad, "t1"), submit(good, "t2")])

    run = run_agent(client, Toolbox(s.context, s.documents), Settings(), mode="mock")

    assert (run.termination, run.accepted, run.submit_rejections, run.api_calls) == ("completed", True, 1, 2)
    feedback = run.tool_calls[0].output
    assert feedback.startswith("REJECTED.") and run.tool_calls[0].is_error
    assert f'bank_balances[0].account "{account}" is not the code of a bank account' in feedback
    assert 'Bank account codes: "1000" (' in feedback  # actionable: the valid code is named
    # The rejection reached the model before the loop ended.
    sent_back = client.requests[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] and sent_back["content"] == feedback
    rec = build_result(s, run).bank_reconciliation[0]
    assert rec.account == "1000" and rec.status in ("reconciled", "unreconciled") and rec.ledger_balance is not None


def test_uncorrected_descriptive_account_never_reconciles_or_shows_zero():
    s = load_scenario("a_normal")
    bad = gold_raw("a_normal")
    bad["bank_balances"][0]["account"] = LIVE_ACCOUNT_NAMES[0]
    client = ScriptedClient([submit(bad, f"t{i}") for i in range(3)])
    run = run_agent(client, Toolbox(s.context, s.documents), Settings(max_submit_retries=2), mode="mock")
    assert (run.termination, run.accepted) == ("unresolved", False)

    result = build_result(s, run)
    assert result.ledger_status == "incomplete"
    (rec,) = result.bank_reconciliation
    assert rec.status == "unverified" and rec.statement_balance == Decimal("10400.00")
    assert rec.ledger_balance is None and rec.difference is None
    assert any("proposal [bank_balance]" in line for line in [c.output for c in run.tool_calls])


# 2. Review issue semantics (scenario A) ---------------------------------------------------


RECEIVABLE_REMARK = "Contoso invoice SI-0042 is partly paid; EUR 1,800.00 remains outstanding."


def test_normal_receivable_reported_as_issue_still_holds_back_named_entries():
    """Guard unchanged: an issue on entries downgrades them; nothing auto-approves them."""
    raw = gold_raw("a_normal")
    raw["issues"] = [
        {
            "kind": "missing_info",
            "description": RECEIVABLE_REMARK,
            "doc_ids": ["D002", "D004"],
            "entry_ids": ["E2", "E4"],
        }
    ]
    r = build_result(load_scenario("a_normal"), accepted(raw))
    assert r.ledger_status == "partial" and r.excluded == {"E2": "needs_review", "E4": "needs_review"}
    assert r.balances.get("1100", Decimal(0)) == 0  # the receivable is missing from the provisional ledger


def test_normal_receivable_as_summary_remark_gives_complete_ledger():
    raw = gold_raw("a_normal")
    _, expected = load_expected("a_normal")
    raw["summary"] = RECEIVABLE_REMARK
    r = build_result(load_scenario("a_normal"), accepted(raw))
    assert r.ledger_status == "complete" and r.excluded == {}
    assert r.balances["1100"] == Decimal(expected["closing_balances"]["1100"]) == Decimal("1800.00")


# 3. Issue-to-entry association (scenario C) -------------------------------------------------


def c_without_settlement(entry_ids: list[str]) -> dict:
    """The live pattern: disputed settlement withheld, contradiction reported."""
    raw = gold_raw("c_inconsistent")
    raw["entries"] = [e for e in raw["entries"] if e["event_type"] != "supplier_payment"]
    raw["issues"][0]["entry_ids"] = entry_ids
    return raw


def test_contradiction_linked_to_supported_invoice_excludes_it():
    r = build_result(load_scenario("c_inconsistent"), accepted(c_without_settlement(["E1"])))
    assert r.excluded == {"E1": "needs_review"} and r.posted_entry_ids == []
    assert r.balances.get("2000", Decimal(0)) == 0  # the payable is lost from the provisional ledger


def test_proposal_level_contradiction_keeps_invoice_and_difference_visible():
    _, expected = load_expected("c_inconsistent")
    r = build_result(load_scenario("c_inconsistent"), accepted(c_without_settlement([])))
    assert r.posted_entry_ids == ["E1"] and r.excluded == {}
    assert r.report.assessments[0].status == "validated"
    assert r.balances == {k: Decimal(v) for k, v in expected["closing_balances"].items()}
    assert r.ledger_status == "partial"  # the open contradiction still needs a human
    assert any("unresolved issue" in n for n in r.notes)
    (rec,) = r.bank_reconciliation
    assert (rec.status, rec.difference) == ("unreconciled", Decimal("-1200.00"))  # not hidden, not invented
