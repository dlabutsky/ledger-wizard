"""Unit tests: the ledger-wizard-replay command (workflow.replay_trace stubbed)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ledger_wizard import replay
from ledger_wizard import replay as replay_cli
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.traces import ReplayReport

pytestmark = pytest.mark.unit


@pytest.fixture
def trace_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    for name in ("2026-11-29T09-00-00_a_normal_live.json", "2026-11-30T10-00-00_c_inconsistent_live.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "argv, listed",
    [
        (["--list"], ["2026-11-30T10-00-00_c_inconsistent_live.json", "2026-11-29T09-00-00_a_normal_live.json"]),
        ([], ["2026-11-30T10-00-00_c_inconsistent_live.json", "2026-11-29T09-00-00_a_normal_live.json"]),
        (["--list", "--scenario", "a_normal"], ["2026-11-29T09-00-00_a_normal_live.json"]),
    ],
)
def test_list_traces(trace_dir, capsys, argv, listed):
    assert replay.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"{len(listed)} trace(s) in {trace_dir}" and [line.strip() for line in out[1:]] == listed


def stub_replay(monkeypatch, differences=(), compatibility=()):
    seen = []
    rep = ReplayReport(
        trace="t.json",
        recorded_at="2026-11-30T10:00:00+00:00",
        recorded_mode="live",
        recorded_model="claude-haiku-5-5",
        differences=list(differences),
        compatibility=list(compatibility),
    )
    run = AgentRun(
        mode="replay",
        model="claude-haiku-5-5",
        termination="completed",
        api_calls=2,
        input_tokens=3456,
        output_tokens=789,
    )
    result = SimpleNamespace(scenario="a_normal", ledger_status="partial", run=run, replay=rep)
    monkeypatch.setattr(replay, "replay_trace", lambda path: seen.append(path) or result)
    return seen


def test_exact_reproduction_exits_zero_with_ascii_output(monkeypatch, capsys):
    seen = stub_replay(monkeypatch)
    assert replay.main(["t.json"]) == 0
    out = capsys.readouterr().out
    assert seen == [Path("t.json")] and out.isascii()  # no garbled separators on a Windows console
    assert "scenario a_normal | recorded 2026-11-30T10:00:00+00:00 (live, claude-haiku-5-5)" in out
    assert "termination completed | ledger status partial | 2 recorded responses | 3,456 in / 789 out tokens" in out
    assert (
        "input compatibility: compatible\n  execution results: identical\n  final result: not compared (this "
        "trace has no final-result snapshot; it is never rebuilt from current code)\n  verdict: EXACT "
        "REPRODUCTION"
    ) in out


def test_execution_differences_exit_one(monkeypatch, capsys):
    stub_replay(monkeypatch, differences=["termination: recorded completed, replayed api_error"])
    assert replay.main(["t.json"]) == 1
    out = capsys.readouterr().out
    assert "execution results: DIFFER\n    - termination: recorded completed, replayed api_error" in out
    assert "verdict: NOT REPRODUCED" in out and "EXACT" not in out


def test_incompatible_inputs_exit_one_even_with_identical_results(monkeypatch, capsys):
    stub_replay(monkeypatch, compatibility=["documents changed, added or removed since recording: D001"])
    assert replay.main(["t.json"]) == 1
    out = capsys.readouterr().out
    assert "input compatibility: INCOMPATIBLE\n    - documents changed, added or removed since recording: D001" in out
    assert "execution results: identical" in out and "verdict: DIAGNOSTIC REPLAY ONLY" in out
    assert "EXACT" not in out and out.isascii()


def test_the_replay_cli_reports_final_result_and_provenance(monkeypatch, capsys):
    rep = ReplayReport(
        trace="t.json",
        recorded_at="2026-12-01",
        recorded_mode="live",
        recorded_model="m",
        compatibility=[],
        differences=[],
        final_result="different",
        final_result_differences=["balances.1000: '1.00' != '2.00'"],
        provenance={"status": "partially_verifiable", "unverifiable": ["scenarios"], "differences": []},
    )
    result = SimpleNamespace(
        replay=rep,
        scenario="unit",
        ledger_status="partial",
        run=SimpleNamespace(termination="completed", model_calls=[1], api_calls=1, input_tokens=1, output_tokens=1),
    )
    monkeypatch.setattr(replay_cli, "replay_trace", lambda path: result)
    assert replay_cli.main(["t.json"]) == 1
    out = capsys.readouterr().out
    assert "final result: DIFFERS from the recorded snapshot\n    - balances.1000: '1.00' != '2.00'" in out
    assert "provenance: partially verifiable (not recorded: scenarios)" in out and "NOT REPRODUCED" in out
