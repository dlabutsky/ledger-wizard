"""Trace recording and replay support for agent runs.

A trace is one JSON file per run with what is needed to audit it and re-execute it offline:

* configuration (``Settings``: model, inference settings, limits, prices; it holds no secrets),
* the system prompt, tool schemas and task message that were sent,
* SHA-256 hashes of the source documents and of the accounting context,
* every raw model response with usage and latency, every tool call with its input and result,
* timing, token totals, termination status and error.

Traces are written to ``~/.ledgerwizard/traces`` (Linux/macOS) / ``%USERPROFILE%\\.ledgerwizard\\traces``
(Windows), i.e. ``Path.home() / ".ledgerwizard" / "traces"`` (override: ``LEDGERWIZARD_TRACE_DIR``),
outside the repository. Replay (``workflow.replay_trace``) feeds the recorded model responses back
through the *current* tools, validation and accounting code, makes no API call, and reports input
compatibility (prompt, tools, task message, documents, accounting context, configuration fields)
separately from execution-result differences. Only compatible inputs with identical results count as
an exact reproduction; anything else is a diagnostic replay.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import AgentRun
from ledger_wizard.agent.prompts import SYSTEM_PROMPT, task_message
from ledger_wizard.agent.tools import TOOL_SCHEMAS, get_accounting_context
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario

TRACE_FORMAT = 1
TRACE_DIR_ENV = "LEDGERWIZARD_TRACE_DIR"
_COMPARED = ("name", "input", "output", "is_error")


class ReplayReport(BaseModel):
    """Outcome of a replay.

    * exact reproduction: inputs and configuration compatible AND execution results identical;
    * diagnostic replay: inputs or configuration differ, so it is never a reproduction, even if
      the re-executed results happen to match;
    * not reproduced: inputs compatible, but execution results differ.
    """

    trace: str  # path of the replayed trace file
    recorded_at: str
    recorded_mode: str
    recorded_model: str
    compatibility: list[str]  # input/configuration differences vs the recording; empty = compatible
    differences: list[str]  # execution-result differences of the re-executed run; empty = identical

    @property
    def status(self) -> Literal["exact", "diagnostic", "not_reproduced"]:
        if self.compatibility:
            return "diagnostic"
        return "not_reproduced" if self.differences else "exact"

    @property
    def exact(self) -> bool:
        return self.status == "exact"


def default_trace_dir() -> Path:
    return Path(os.environ.get(TRACE_DIR_ENV) or Path.home() / ".ledgerwizard" / "traces")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_hashes(scenario: Scenario) -> dict[str, str]:
    return {d.doc_id: _sha256(d.text) for d in scenario.documents}


def context_hash(scenario: Scenario) -> str:
    """Fingerprint of the full accounting context (chart, opening balances, rules, policies, period)."""
    return _sha256(scenario.context.model_dump_json())


def build_trace(scenario: Scenario, settings: Settings, run: AgentRun) -> dict[str, Any]:
    return {
        "format": TRACE_FORMAT,
        "scenario": scenario.name,
        "settings": asdict(settings),
        "system_prompt": SYSTEM_PROMPT,
        "tools": TOOL_SCHEMAS,
        "task_message": task_message(scenario.context, scenario.documents),
        "documents": document_hashes(scenario),
        "accounting_context": context_hash(scenario),
        "run": run.model_dump(mode="json"),
    }


def trace_filename(trace: dict[str, Any]) -> str:
    stamp = trace["run"]["started_at"][:19].replace(":", "-")
    return f"{stamp}_{trace['scenario']}_{trace['run']['mode']}.json"


def save_trace(trace: dict[str, Any], directory: Path) -> Path:
    """Write a new trace file; never overwrites an existing one."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / trace_filename(trace)
    with path.open("x", encoding="utf-8") as f:
        json.dump(trace, f, indent=2, ensure_ascii=False)
    return path


def load_trace(path: Path) -> dict[str, Any]:
    trace = json.loads(Path(path).read_text(encoding="utf-8"))
    if trace.get("format") != TRACE_FORMAT:
        raise ValueError(f"{path}: unsupported trace format {trace.get('format')!r}")
    return trace


def list_traces(directory: Path, scenario: str | None = None) -> list[Path]:
    """Trace files, newest first, optionally only for one scenario."""
    if not directory.is_dir():
        return []
    paths = sorted(directory.glob("*.json"), reverse=True)
    return [p for p in paths if scenario is None or p.stem.split("_", 1)[-1].rsplit("_", 1)[0] == scenario]


def replay_client(trace: dict[str, Any]) -> ScriptedClient:
    calls = trace["run"]["model_calls"]
    responses = [{k: c["response"][k] for k in ("content", "stop_reason", "usage")} for c in calls]
    return ScriptedClient(responses, model=trace["run"]["model"])


def replay_settings(trace: dict[str, Any]) -> Settings:
    """The recorded limits (so the loop takes the same path), mode 'replay', never recording."""
    known = {f.name for f in fields(Settings)}
    recorded = {k: v for k, v in trace["settings"].items() if k in known}
    return Settings(**(recorded | {"mode": "replay", "record_traces": False}))


def compare_runs(recorded: dict[str, Any], replayed: AgentRun) -> list[str]:
    diffs = []
    if recorded["termination"] != replayed.termination:
        diffs.append(f"termination: recorded {recorded['termination']}, replayed {replayed.termination}")
    old, new = recorded["tool_calls"], [c.model_dump(mode="json") for c in replayed.tool_calls]
    if len(old) != len(new):
        diffs.append(f"tool calls: recorded {len(old)}, replayed {len(new)}")
    for i, (a, b) in enumerate(zip(old, new), 1):
        changed = [k for k in _COMPARED if a[k] != b[k]]
        if changed:
            diffs.append(f"tool call #{i} ({a['name']}): {', '.join(changed)} differ")
    return diffs


def _context_problem(trace: dict[str, Any], scenario: Scenario) -> str | None:
    if "accounting_context" in trace:
        return None if trace["accounting_context"] == context_hash(scenario) else "accounting context changed"
    # Traces recorded before the context hash existed: compare the context rendering the model received.
    rendered = [c["output"] for c in trace["run"]["tool_calls"]
                if c["name"] == "get_accounting_context" and not c["is_error"]]
    if not rendered:
        return "accounting context not recorded in this trace; compatibility cannot be verified"
    if rendered[0] != get_accounting_context(scenario.context):
        return "accounting context changed (recorded get_accounting_context result differs)"
    return None


# Settings added in Checkpoint 8.2 for the RAG pipelines only. The accounting agent never reads them (its
# ``LiveClient`` keeps the SDK's timeout and retries), so traces recorded before they existed, or with other values,
# replay the accounting run identically. Only these two are exempt; any other missing or unknown field still counts.
RAG_ONLY_SETTINGS = frozenset({"rag_timeout_s", "rag_max_retries"})


def compatibility_issues(trace: dict[str, Any], scenario: Scenario) -> list[str]:
    """Differences between the recorded inputs/configuration and the current ones (empty = compatible).

    Any entry here rules out an exact reproduction, whatever the re-executed results are.
    """
    issues = []
    if trace["system_prompt"] != SYSTEM_PROMPT:
        issues.append("system prompt changed since recording (recorded responses came from the old prompt)")
    if trace["tools"] != TOOL_SCHEMAS:
        issues.append("tool schemas changed since recording")
    if trace["task_message"] != task_message(scenario.context, scenario.documents):
        issues.append("task message changed since recording")
    current = document_hashes(scenario)
    changed = sorted(d for d in trace["documents"].keys() | current.keys() if trace["documents"].get(d) != current.get(d))
    if changed:
        issues.append(f"documents changed, added or removed since recording: {', '.join(changed)}")
    problem = _context_problem(trace, scenario)
    if problem:
        issues.append(problem)
    known = {f.name for f in fields(Settings)}
    unknown = sorted(trace["settings"].keys() - known)
    missing = sorted(known - trace["settings"].keys() - RAG_ONLY_SETTINGS)
    if unknown or missing:
        issues.append(f"configuration fields differ (not supported now: {', '.join(unknown) or '-'}; "
                      f"not recorded: {', '.join(missing) or '-'})")
    return issues
