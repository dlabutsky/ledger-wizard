"""Record-and-replay on the real scenario files (scripted responses stand in for the live API; no network)."""

import json
from pathlib import Path

import pytest
from conftest import SCENARIOS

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
    assert replayed.replay.differences == [] and replayed.replay.notes == []
    assert replayed.ledger_status == original.ledger_status
    assert replayed.balances == original.balances
    assert [r.model_dump() for r in replayed.bank_reconciliation] == [r.model_dump() for r in original.bank_reconciliation]
    assert replay_main([str(path)]) == 0


def test_replay_flags_a_document_edited_after_recording(trace_dir):
    path = Path(recorded("b_duplicate").trace_path)
    trace = json.loads(path.read_text(encoding="utf-8"))
    trace["documents"]["D002"] = "0" * 64
    path.write_text(json.dumps(trace), encoding="utf-8")
    assert replay_trace(path).replay.notes == ["documents changed, added or removed since recording: D002"]
