"""Unit tests: workflow orchestration and result classification (agent run stubbed, in-memory books)."""

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import bank_claim, good_proposal_dict

from ledger_wizard import workflow
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import Proposal

pytestmark = pytest.mark.unit


@pytest.fixture
def scenario(books):
    return SimpleNamespace(name="unit", context=books.context, documents=books.documents)


def agent_run(proposal=None, accepted=True, termination="completed"):
    p = Proposal.model_validate(proposal) if isinstance(proposal, dict) else proposal
    return AgentRun(mode="mock", model="m", termination=termination, accepted=accepted, proposal=p)


# ------------------------------------------------------------------ make_client / run_scenario


def test_make_client_mock_loads_scenario_script(tmp_path, monkeypatch):
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "mock_run.json").write_text(json.dumps({"responses": []}), encoding="utf-8")
    monkeypatch.setattr(workflow, "SCENARIOS_DIR", tmp_path)
    assert isinstance(workflow.make_client("s", Settings(mode="mock")), ScriptedClient)


def test_make_client_live_uses_settings(monkeypatch):
    monkeypatch.setattr(workflow, "LiveClient", lambda settings: ("live", settings.model))
    assert workflow.make_client("s", Settings(mode="live", model="m1")) == ("live", "m1")


def test_make_client_rejects_unknown_mode():
    with pytest.raises(ValueError, match="unknown mode 'replay'"):
        workflow.make_client("s", Settings(mode="replay"))


def test_run_scenario_wires_scenario_client_and_settings(scenario, monkeypatch):
    seen = {}

    def fake_run_agent(client, toolbox, settings, mode):
        seen.update(client=client, toolbox=toolbox, settings=settings, mode=mode)
        return agent_run(good_proposal_dict())

    monkeypatch.setattr(workflow, "load_scenario", lambda name: scenario)
    monkeypatch.setattr(workflow, "run_agent", fake_run_agent)
    s = Settings(mode="mock")
    result = workflow.run_scenario("unit", s, client="CLIENT")
    assert seen["client"] == "CLIENT" and seen["settings"] is s and seen["mode"] == "mock"
    assert isinstance(seen["toolbox"], Toolbox) and seen["toolbox"].documents is scenario.documents
    assert result.scenario == "unit" and result.ledger_status == "complete"


def test_run_scenario_defaults_to_env_settings_and_made_client(scenario, monkeypatch):
    env_settings = Settings(mode="mock", max_iterations=3)
    monkeypatch.setattr(workflow, "load_scenario", lambda name: scenario)
    monkeypatch.setattr(workflow.Settings, "from_env", classmethod(lambda cls: env_settings))
    monkeypatch.setattr(workflow, "make_client", lambda name, settings: ("made", name, settings))
    calls = []
    monkeypatch.setattr(workflow, "run_agent", lambda c, t, s, mode: calls.append((c, s)) or agent_run())
    workflow.run_scenario("unit")
    assert calls == [(("made", "unit", env_settings), env_settings)]


# ------------------------------------------------------------------ trace recording / replay


def submit_script(raw):
    return [
        {
            "content": [{"type": "tool_use", "id": "t1", "name": "submit_proposal", "input": raw}],
            "usage": {"input_tokens": 900, "output_tokens": 300},
        }
    ]


@pytest.fixture
def trace_dir(monkeypatch, tmp_path, scenario):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(workflow, "load_scenario", lambda name: scenario)
    return tmp_path


def test_live_run_is_recorded_outside_the_repo(trace_dir):
    result = workflow.run_scenario(
        "unit", Settings(mode="live"), client=ScriptedClient(submit_script(good_proposal_dict()))
    )
    (path,) = trace_dir.glob("*.json")
    assert result.trace_path == str(path) and path.name.endswith("_unit_live.json")
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert (
        trace["run"]["termination"] == "completed"
        and trace["run"]["model_calls"][0]["response"]["usage"]["input_tokens"] == 900
    )
    assert trace["run"]["tool_calls"][0]["output"].startswith("ACCEPTED.")


@pytest.mark.parametrize("settings", [Settings(mode="mock"), Settings(mode="live", record_traces=False)])
def test_mock_runs_and_disabled_recording_write_no_trace(trace_dir, settings):
    result = workflow.run_scenario("unit", settings, client=ScriptedClient(submit_script(good_proposal_dict())))
    assert result.trace_path == "" and list(trace_dir.iterdir()) == []


def test_failed_trace_write_keeps_the_result(trace_dir, monkeypatch):
    def refuse(trace, directory):
        raise PermissionError("denied")

    monkeypatch.setattr(workflow, "save_trace", refuse)
    result = workflow.run_scenario(
        "unit", Settings(mode="live"), client=ScriptedClient(submit_script(good_proposal_dict()))
    )
    assert result.ledger_status == "complete" and result.trace_path == ""
    assert result.notes[-1] == "Trace could not be saved: denied"


def test_replay_reexecutes_recorded_responses_identically(trace_dir):
    live = workflow.run_scenario(
        "unit",
        Settings(mode="live", max_iterations=3),
        client=ScriptedClient(submit_script(good_proposal_dict()), model="claude-haiku-5-5"),
    )
    replayed = workflow.replay_trace(Path(live.trace_path))
    assert replayed.run.mode == "replay" and replayed.run.model == "claude-haiku-5-5"
    assert (replayed.run.input_tokens, replayed.run.output_tokens) == (900, 300)  # recorded usage
    assert replayed.ledger_status == live.ledger_status == "complete"
    rep = replayed.replay
    assert (rep.trace, rep.recorded_mode, rep.recorded_model) == (live.trace_path, "live", "claude-haiku-5-5")
    assert rep.recorded_at == live.run.started_at and rep.differences == [] and rep.compatibility == [] and rep.exact
    assert replayed.trace_path == "" and len(list(trace_dir.iterdir())) == 1  # a replay is never recorded


def test_replay_detects_changed_validation_outcome(trace_dir):
    """A recording accepted under older rules: today's validation rejects the same response."""
    raw = good_proposal_dict()
    live = workflow.run_scenario("unit", Settings(mode="live"), client=ScriptedClient(submit_script(raw)))
    path = Path(live.trace_path)
    trace = json.loads(path.read_text(encoding="utf-8"))
    trace["run"]["model_calls"][0]["response"]["content"][0]["input"]["bank_balances"][0]["account"] = "Bank account"
    path.write_text(json.dumps(trace), encoding="utf-8")

    rep = workflow.replay_trace(path).replay
    assert rep.differences[0] == "termination: recorded completed, replayed api_error"  # script exhausted after reject
    assert "tool call #1 (submit_proposal): input, output, is_error differ" in rep.differences
    assert rep.compatibility == [] and rep.status == "not_reproduced"


# ------------------------------------------------------------------------ build_result


def test_no_proposal_is_unavailable_without_statements(scenario):
    r = workflow.build_result(scenario, agent_run(None, accepted=False, termination="max_iterations"))
    assert r.ledger_status == "unavailable" and r.report is None and r.balance_sheet is None
    assert any("max_iterations" in n for n in r.notes) and any("No proposal" in n for n in r.notes)


def test_complete_result_has_all_statements(scenario):
    r = workflow.build_result(scenario, agent_run(good_proposal_dict()))
    assert r.ledger_status == "complete" and r.notes == [] and r.excluded == {}
    assert r.posted_entry_ids == ["E1", "E2"] and r.balances["1000"] == Decimal("4000.00")
    assert r.trial_balance.balanced and r.balance_sheet.balanced
    assert r.profit_and_loss.net_income == Decimal("-1000.00")
    assert [x.status for x in r.bank_reconciliation] == ["reconciled"]
    assert {a.code for a in r.general_ledger} >= {"1000", "2000", "6100"}


def test_unsuccessful_run_is_incomplete_even_if_entries_validate(scenario):
    r = workflow.build_result(scenario, agent_run(good_proposal_dict(), accepted=False, termination="unresolved"))
    assert r.ledger_status == "incomplete" and "did not complete" in r.notes[0]


def test_revalidation_ignores_agent_time_results(scenario):
    p = good_proposal_dict()
    p["entries"][0]["evidence"][0]["quote"] = "Total due: EUR 9,999.00"  # would not have been accepted
    r = workflow.build_result(scenario, agent_run(p))
    assert r.excluded == {"E1": "rejected", "E2": "needs_review"}
    assert "2 entries excluded" in " ".join(r.notes) and r.ledger_status == "partial"


@pytest.mark.parametrize(
    "change, note",
    [
        (lambda p: p["entries"][1].update(confidence="low"), "1 entry excluded"),
        (
            lambda p: p["issues"].append({"kind": "other", "description": "x", "doc_ids": [], "entry_ids": []}),
            "1 unresolved issue(s)",
        ),
        (lambda p: p.update(bank_balances=[]), "unavailable"),
        (lambda p: p.update(bank_balances=[bank_claim(balance="1.00")]), "unverified"),
    ],
)
def test_partial_when_anything_is_open(scenario, change, note):
    p = good_proposal_dict()
    change(p)
    r = workflow.build_result(scenario, agent_run(p))
    assert r.ledger_status == "partial" and note in " ".join(r.notes)


def test_partial_when_entry_flagged_but_human_approved(scenario):
    p = good_proposal_dict()
    p["entries"][1]["confidence"] = "low"
    r = workflow.build_result(scenario, agent_run(p), approved_ids=frozenset({"E2"}))
    assert r.posted_entry_ids == ["E1", "E2"] and r.excluded == {}
    assert r.ledger_status == "partial"  # still not "complete": a status is needs_review


def test_empty_proposal_is_noted(scenario):
    r = workflow.build_result(scenario, agent_run({"bank_balances": [bank_claim()]}))
    assert "No accounting events were proposed." in r.notes
    assert r.ledger_status == "partial" and r.bank_reconciliation[0].status == "unreconciled"


def test_empty_proposal_without_bank_statement_can_be_complete(books):
    quote_only = SimpleNamespace(name="q", context=books.context, documents=books.documents[:1])
    r = workflow.build_result(quote_only, agent_run({}))
    assert r.ledger_status == "complete" and r.bank_reconciliation == []


def test_unreferenced_documents_are_reported_but_do_not_change_status(scenario):
    """Regression (F3): a document nobody cites is surfaced as a diagnostic, not as an error."""
    p = good_proposal_dict()  # cites D001 (invoice) and D003 (bank line + closing balance), never D002
    r = workflow.build_result(scenario, agent_run(p))
    assert r.unreferenced_documents == ["D002"] and r.ledger_status == "complete"


def test_documents_cited_only_by_issues_or_bank_claims_count_as_referenced(scenario):
    p = {
        "issues": [{"kind": "other", "description": "x", "doc_ids": ["D002"], "entry_ids": []}],
        "bank_balances": [bank_claim()],
    }
    assert workflow.unreferenced_documents(Proposal.model_validate(p), scenario.documents) == ["D001"]
    assert workflow.build_result(scenario, agent_run(None, accepted=False)).unreferenced_documents == []
