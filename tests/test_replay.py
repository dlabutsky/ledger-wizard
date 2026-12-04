"""Record-and-replay on the real scenario files (scripted responses stand in for the live API; no network)."""

import json
import shutil
from pathlib import Path

import pytest
from conftest import SCENARIOS

from ledger_wizard import ingestion
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import SCENARIOS_DIR
from ledger_wizard.replay import main as replay_main
from ledger_wizard.workflow import replay_trace, run_scenario

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def trace_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    return tmp_path


def recorded(name: str):
    client = ScriptedClient.from_file(SCENARIOS_DIR / name / "mock_run.json")
    return run_scenario(name, Settings(mode="live"), client=client)  # "live" path: recording enabled


@pytest.mark.parametrize("name", SCENARIOS)
def test_recorded_run_replays_identically(name, trace_dir):
    original = recorded(name)
    path = Path(original.trace_path)
    assert path.parent == trace_dir

    trace = json.loads(path.read_text(encoding="utf-8"))
    run = trace["run"]
    assert run["termination"] == original.run.termination and run["api_calls"] == len(run["model_calls"])
    assert all("usage" in c["response"] and c["latency_ms"] >= 0 for c in run["model_calls"])
    assert [c["name"] for c in run["tool_calls"]] == [c.name for c in original.run.tool_calls]
    assert trace["settings"]["model"] == "claude-haiku-5-5" and trace["settings"]["max_tokens"] == 2048

    replayed = replay_trace(path)
    assert replayed.replay.differences == [] and replayed.replay.compatibility == []
    assert replayed.replay.status == "exact"
    assert replayed.ledger_status == original.ledger_status
    assert replayed.balances == original.balances
    assert [r.model_dump() for r in replayed.bank_reconciliation] == [
        r.model_dump() for r in original.bank_reconciliation
    ]
    assert replay_main([str(path)]) == 0


@pytest.fixture
def edited_scenarios(monkeypatch, tmp_path):
    """Record against the real scenario B, then replay against an edited copy (the repo is never modified)."""
    path = Path(recorded("b_duplicate").trace_path)
    copy = tmp_path / "scenarios"
    shutil.copytree(SCENARIOS_DIR / "b_duplicate", copy / "b_duplicate")
    monkeypatch.setattr(ingestion, "SCENARIOS_DIR", copy)
    return path, copy / "b_duplicate"


def edit(path: Path, change) -> None:
    path.write_text(change(path.read_text(encoding="utf-8")), encoding="utf-8")


def test_trailing_whitespace_gives_identical_results_but_no_reproduction(edited_scenarios, capsys):
    trace, scenario = edited_scenarios
    edit(next((scenario / "documents").glob("D001*")), lambda t: t + "\n\n")
    rep = replay_trace(trace).replay
    assert rep.differences == []  # the model never saw the whitespace (document text is stripped)
    assert rep.compatibility == ["documents changed, added or removed since recording: D001"]
    assert rep.status == "diagnostic" and not rep.exact
    assert replay_main([str(trace)]) == 1 and "DIAGNOSTIC REPLAY ONLY" in capsys.readouterr().out


def test_material_document_change_is_incompatible_and_changes_results(edited_scenarios):
    trace, scenario = edited_scenarios
    edit(next((scenario / "documents").glob("D002*")), lambda t: t.replace("EUR 1,000.00", "EUR 1,100.00"))
    result = replay_trace(trace)
    rep = result.replay
    assert rep.compatibility == ["documents changed, added or removed since recording: D002"]
    assert "tool call #2 (read_documents): output differ" in rep.differences and rep.status == "diagnostic"
    assert result.ledger_status != "complete"  # diagnostic replay still runs on the changed inputs


def test_changed_accounting_context_is_incompatible(edited_scenarios):
    trace, scenario = edited_scenarios
    edit(scenario / "context.toml", lambda t: t.replace("policies = [", 'policies = [\n  "An extra policy.",', 1))
    rep = replay_trace(trace).replay
    assert rep.compatibility == ["accounting context changed"] and rep.status == "diagnostic"
    assert "tool call #1 (get_accounting_context): output differ" in rep.differences
