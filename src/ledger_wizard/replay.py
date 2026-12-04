"""``ledger-wizard-replay``: list recorded traces or re-execute one offline (no API calls).

    uv run ledger-wizard-replay --list [--scenario a_normal]
    uv run ledger-wizard-replay <trace.json>

Exit code 0 only for an exact reproduction (compatible inputs and identical execution results);
1 if inputs/configuration are incompatible or execution results differ. Output is ASCII-only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ledger_wizard.traces import default_trace_dir, list_traces
from ledger_wizard.workflow import replay_trace

FINAL_RESULT = {
    "identical": "identical to the recorded snapshot",
    "different": "DIFFERS from the recorded snapshot",
    "unavailable": "not compared (this trace has no final-result snapshot; it is never rebuilt from current code)",
    "missing": "MISSING: this format-2 trace should carry a final-result snapshot but does not",
}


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
    print(f"  scenario {result.scenario} | recorded {rep.recorded_at} ({rep.recorded_mode}, {rep.recorded_model})")
    print(
        f"  termination {run.termination} | ledger status {result.ledger_status} | "
        f"{run.api_calls} recorded responses | {run.input_tokens:,} in / {run.output_tokens:,} out tokens"
    )
    print(f"  input compatibility: {'INCOMPATIBLE' if rep.compatibility else 'compatible'}")
    for issue in rep.compatibility:
        print(f"    - {issue}")
    print(f"  execution results: {'DIFFER' if rep.differences else 'identical'}")
    for diff in rep.differences:
        print(f"    - {diff}")
    print(f"  final result: {FINAL_RESULT[rep.final_result]}")
    for diff in rep.final_result_differences:
        print(f"    - {diff}")
    if rep.provenance:
        print(
            f"  provenance: {rep.provenance['status'].replace('_', ' ')}"
            + (
                f" (not recorded: {', '.join(rep.provenance['unverifiable'])})"
                if rep.provenance["unverifiable"]
                else ""
            )
        )
    print(
        "  verdict: "
        + {
            "exact": "EXACT REPRODUCTION",
            "not_reproduced": "NOT REPRODUCED (compatible inputs, different execution results)",
            "diagnostic": "DIAGNOSTIC REPLAY ONLY (inputs or configuration differ; not a reproduction)",
        }[rep.status]
    )
    return 0 if rep.exact else 1
