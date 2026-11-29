"""``ledger-wizard-replay``: list recorded traces or re-execute one offline (no API calls).

    uv run ledger-wizard-replay --list [--scenario a_normal]
    uv run ledger-wizard-replay <trace.json>

Exit code 0 if the replay behaves exactly like the recording, 1 if it differs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ledger_wizard.traces import default_trace_dir, list_traces
from ledger_wizard.workflow import replay_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-replay", description=__doc__.splitlines()[0])
    parser.add_argument("trace", nargs="?", type=Path, help="trace file to replay")
    parser.add_argument("--list", action="store_true", help="list recorded traces (newest first)")
    parser.add_argument("--scenario", help="with --list: only this scenario")
    args = parser.parse_args(argv)

    if args.list or args.trace is None:
        directory = default_trace_dir()
        paths = list_traces(directory, args.scenario)
        print(f"{len(paths)} trace(s) in {directory}")
        for p in paths:
            print(f"  {p.name}")
        return 0

    result = replay_trace(args.trace)
    rep, run = result.replay, result.run
    print(f"Replayed {rep.trace}")
    print(f"  scenario {result.scenario} · recorded {rep.recorded_at} ({rep.recorded_mode}, {rep.recorded_model})")
    print(f"  termination {run.termination} · ledger status {result.ledger_status} · "
          f"{run.api_calls} recorded responses · {run.input_tokens:,} in / {run.output_tokens:,} out tokens")
    for note in rep.notes:
        print(f"  note: {note}")
    if not rep.differences:
        print("  identical to the recorded run")
        return 0
    for diff in rep.differences:
        print(f"  DIFFERS: {diff}")
    return 1
