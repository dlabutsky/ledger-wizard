"""Unit tests: the ledger-wizard-replay command (workflow.replay_trace stubbed)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ledger_wizard import replay
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.traces import ReplayReport

pytestmark = pytest.mark.unit


@pytest.fixture
def trace_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    for name in ("2026-11-29T09-00-00_a_normal_live.json", "2026-11-30T10-00-00_c_inconsistent_live.json"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("argv, listed", [
    (["--list"], ["2026-11-30T10-00-00_c_inconsistent_live.json", "2026-11-29T09-00-00_a_normal_live.json"]),
    ([], ["2026-11-30T10-00-00_c_inconsistent_live.json", "2026-11-29T09-00-00_a_normal_live.json"]),
    (["--list", "--scenario", "a_normal"], ["2026-11-29T09-00-00_a_normal_live.json"]),
])
def test_list_traces(trace_dir, capsys, argv, listed):
    assert replay.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"{len(listed)} trace(s) in {trace_dir}" and [line.strip() for line in out[1:]] == listed


def stub_replay(monkeypatch, differences, notes=()):
    seen = []
    rep = ReplayReport(trace="t.json", recorded_at="2026-11-30T10:00:00+00:00", recorded_mode="live",
                       recorded_model="claude-haiku-5-5", differences=differences, notes=list(notes))
    run = AgentRun(mode="replay", model="claude-haiku-5-5", termination="completed", api_calls=2,
                   input_tokens=3456, output_tokens=789)
    result = SimpleNamespace(scenario="a_normal", ledger_status="partial", run=run, replay=rep)
    monkeypatch.setattr(replay, "replay_trace", lambda path: seen.append(path) or result)
    return seen


def test_replay_identical_exits_zero(monkeypatch, capsys):
    seen = stub_replay(monkeypatch, [])
    assert replay.main(["t.json"]) == 0
    out = capsys.readouterr().out
    assert seen == [Path("t.json")]
    assert "scenario a_normal · recorded 2026-11-30T10:00:00+00:00 (live, claude-haiku-5-5)" in out
    assert "termination completed · ledger status partial · 2 recorded responses · 3,456 in / 789 out tokens" in out
    assert out.rstrip().endswith("identical to the recorded run") and "note:" not in out


def test_replay_with_differences_exits_one(monkeypatch, capsys):
    stub_replay(monkeypatch, ["termination: recorded completed, replayed api_error"], notes=["system prompt changed"])
    assert replay.main(["t.json"]) == 1
    out = capsys.readouterr().out
    assert "  note: system prompt changed" in out
    assert "  DIFFERS: termination: recorded completed, replayed api_error" in out and "identical" not in out
