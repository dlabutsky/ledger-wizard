import json

import pytest
from conftest import load_expected

from ledger_wizard.agent.tools import TOOL_SCHEMAS, Toolbox
from ledger_wizard.ingestion import load_scenario


def make_toolbox(scenario):
    return Toolbox(scenario.context, scenario.documents)


def gold_input(name="b_duplicate"):
    proposal, _ = load_expected(name)
    return json.loads(proposal.model_dump_json())


def test_read_documents_never_resends_content(scenario_b):
    tb = make_toolbox(scenario_b)
    first = tb.execute("read_documents", {"doc_ids": ["D001", "D002"]})
    assert not first.is_error and "KC-2026-031" in first.content
    again = tb.execute("read_documents", {"doc_ids": ["D001", "D003"]})
    assert '<doc id="D001">already provided above</doc>' in again.content
    assert again.content.count("Total due") == 0 and "Closing balance" in again.content


def test_read_unknown_document_is_error(scenario_b):
    out = make_toolbox(scenario_b).execute("read_documents", {"doc_ids": ["D404"]})
    assert out.is_error and "unknown doc_id" in out.content


def test_context_is_compact_and_complete(scenario_b):
    out = make_toolbox(scenario_b).execute("get_accounting_context", {})
    assert "2000 | Accounts Payable | ap" in out.content
    assert "supplier_payment (settlement): ap / bank" in out.content
    assert len(out.content) < 3000


def test_submit_accepts_valid_and_records_proposal(scenario_b):
    tb = make_toolbox(scenario_b)
    out = tb.execute("submit_proposal", gold_input())
    assert out.accepted and out.content.startswith("ACCEPTED") and tb.last_proposal is not None


def test_submit_rejects_errors_with_feedback(scenario_b):
    raw = gold_input()
    raw["entries"][1]["lines"][1]["amount"] = "100.00"
    out = make_toolbox(scenario_b).execute("submit_proposal", raw)
    assert out.is_error and not out.accepted
    assert "REJECTED" in out.content and "E2 [arithmetic]" in out.content


def test_submit_accepts_review_only_flags():
    out = make_toolbox(load_scenario("c_inconsistent")).execute("submit_proposal", gold_input("c_inconsistent"))
    assert out.accepted and "E2 needs_review" in out.content


def test_submit_rejects_bad_format_and_status_field(scenario_b):
    raw = gold_input()
    raw["entries"][0]["status"] = "approved"
    out = make_toolbox(scenario_b).execute("submit_proposal", raw)
    assert out.is_error and "invalid proposal format" in out.content


def test_unknown_tool_and_tool_exception(scenario_b):
    tb = make_toolbox(scenario_b)
    assert tb.execute("delete_ledger", {}).is_error
    assert tb.execute("read_documents", {"doc_ids": None}).is_error


def test_schemas_are_strict_and_closed():
    for tool in TOOL_SCHEMAS:
        assert tool["strict"] is True
        assert tool["input_schema"]["additionalProperties"] is False


pytestmark = pytest.mark.integration
