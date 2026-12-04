"""A bounded runner for the optional LLM judge over saved RAG reports (Checkpoint 13.2).

It reuses the evaluation infrastructure: ``RecordingClient`` and ``InvocationBudget`` (raw requests, raw responses,
errors; a global limit on logical invocations across all supplied reports), the SDK-retry check, atomic report
persistence before and after every judged candidate, ``resolve_references`` (the references each report was graded
with), recorded usage accounting and a provenance manifest of the judge (model, rubric, prompt and schema
fingerprints, inference settings).

* **Mock by default.** ``MockJudgeClient`` is a stand-in that assesses nothing (correctness ``not_assessable``); it
  only exercises the mechanics. Live judging needs an explicit authorization by the caller (CLI flag) and is never
  started automatically.
* **Eligible candidates** are recorded model answers (``decided_by == "model"`` with an answer) whose question kept
  its identity in the verified references. Everything else is skipped with its reason, before any invocation.
* **Limits.** Before each invocation: the global invocation limit and, for live judging, a conservative estimated
  cost (the request's character-based token estimate plus ``max_tokens`` output) against the global budget. The
  invocation budget also refuses at the recording boundary. Live clients must have SDK retries 0; nothing is
  retried.
* **Stops.** A provider failure, a refused invocation or an integration failure (an exception outside the provider
  call) ends the run as fatal. An invalid response is a judge failure for that candidate (never a negative grade)
  and the run continues. An interruption keeps the completed verdicts and the running candidate's exchanges.
* **Outputs.** Valid verdicts become annotation sets of type ``llm_judge`` per input report, with the report and
  candidate fingerprints; they are kept apart from assistant and human grades. A judge is not ground truth.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.provenance import NOT_APPLICABLE, build_manifest, sha256_json, sha256_text
from ledger_wizard.rag.context import estimate_tokens
from ledger_wizard.rag.evals.annotations import candidate_fingerprint, report_fingerprint
from ledger_wizard.rag.evals.dataset import resolve_references
from ledger_wizard.rag.evals.judge import (
    JUDGE_RUBRIC_VERSION,
    JUDGE_SYSTEM_PROMPT,
    JUDGE_TOOL,
    JUDGE_TOOL_NAME,
    JudgeResult,
    JudgeVerdict,
    as_annotation_set,
    judge_answer,
    judge_request,
)
from ledger_wizard.rag.evals.usage import question_usage, report_prices, run_usage
from ledger_wizard.rag.evaluation import (
    ClientConfigurationError,
    InvocationBudget,
    PersistenceError,
    RecordingClient,
    git_commit,
    new_report_path,
    sdk_max_retries,
    transport_record,
    unique_ids,
    write_json_atomic,
)

JUDGE_REPORT_FORMAT = 1
MOCK_JUDGE_MODEL = "mock-judge"


@dataclass(frozen=True)
class JudgeConfig:
    model: str = MOCK_JUDGE_MODEL  # the judge model (live: an explicit choice, e.g. claude-haiku-5-5)
    generation: str = "mock"  # "mock" (default) or "live" (needs authorization by the caller)
    max_calls: int = 60  # logical invocations across all supplied reports
    max_cost_usd: float = 0.05  # estimated, across all supplied reports (live)
    timeout_s: float = 60.0
    sdk_max_retries: int = 0  # live judging never retries
    max_tokens: int = 512
    thinking: str = "disabled"
    effort: str = "low"
    ids: tuple[str, ...] | None = None  # optional question selection


class MockJudgeClient:
    """A stand-in judge: it assesses nothing (``not_assessable``) and only produces a verdict that is consistent with
    the candidate's status, so the runner's mechanics can run offline. It never calls an API."""

    model = MOCK_JUDGE_MODEL
    max_retries = 0

    def create(self, *, system: str, messages: list, tools: list) -> Any:
        case = json.loads(messages[0]["content"].split("\n", 1)[1])
        status = (case.get("candidate_answer") or {}).get("status")
        verdict = {
            "correctness": "not_assessable",
            "completeness": "not_applicable",
            "evidence_support": "not_applicable",
            "abstention": "not_applicable" if status == "answered" else "appropriate",
            "explanation": "Mock judge stand-in: no assessment was made.",
        }
        return ScriptedClient(
            [
                {
                    "content": [{"type": "tool_use", "id": "mock", "name": JUDGE_TOOL_NAME, "input": verdict}],
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                }
            ],
            model=self.model,
        ).create()


def judge_settings(settings: Settings, config: JudgeConfig) -> Settings:
    """The settings a live judge client uses: the judge model and its explicit inference settings."""
    return dataclasses.replace(
        settings,
        model=config.model,
        max_tokens=config.max_tokens,
        thinking=config.thinking,
        effort=config.effort,
        rag_timeout_s=config.timeout_s,
        rag_max_retries=config.sdk_max_retries,
    )


def _plan(
    reports: list[tuple[str, Path]], dataset: Path, ids: tuple[str, ...] | None, history: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inputs and the candidates to judge, resolved before any invocation (references verified per report)."""
    inputs, plan = [], []
    for label, path in reports:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        unique_ids([e["id"] for e in report["questions"]], Path(path).name)
        refs = resolve_references(report, dataset, regrade=False, history=history)
        sha = report_fingerprint(Path(path))
        inputs.append(
            {
                "label": label,
                "report": Path(path).name,
                "report_sha256": sha,
                "references": {k: v for k, v in refs.items() if k != "references"},
                "questions": len(report["questions"]),
            }
        )
        excluded = {x["id"]: x["reason"] for x in refs["excluded"]}
        for e in report["questions"]:
            if ids is not None and e["id"] not in ids:
                continue
            res = e["result"]
            skip = (
                f"reference not verified: {excluded[e['id']]}"
                if e["id"] in excluded
                else f"no recorded model answer (outcome {res.get('outcome')}, decided by {res.get('decided_by')})"
                if res.get("decided_by") != "model" or not res.get("answer")
                else None
            )
            plan.append(
                {
                    "label": label,
                    "report": Path(path).name,
                    "report_sha256": sha,
                    "id": e["id"],
                    "question": e["question"],
                    "answer": res.get("answer"),
                    "evidence": (res.get("context") or {}).get("sources", []),
                    "reference": refs["references"].get(e["id"], {}).get("expected_answer"),
                    "candidate_sha256": candidate_fingerprint(e["id"], e["question"], res.get("answer")),
                    "skip": skip,
                }
            )
    return inputs, plan


def run_judge(
    reports: list[tuple[str, Path]],
    dataset: Path,
    config: JudgeConfig,
    settings: Settings,
    make_client: Any,
    out_dir: Path,
    history: Any = None,
) -> tuple[dict[str, Any], Path]:
    """Judge the eligible recorded answers of ``reports`` under one global invocation and cost budget."""
    live = config.generation == "live"
    if live and config.sdk_max_retries != 0:
        raise ClientConfigurationError("live judging requires SDK retries 0")
    judge_st = judge_settings(settings, config)
    inputs, plan = _plan(reports, dataset, config.ids, history)  # may raise before any invocation
    prices = report_prices(dataclasses.asdict(judge_st))
    report: dict[str, Any] = {
        "format": JUDGE_REPORT_FORMAT,
        "kind": "judge_run",
        "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S"),
        "git_commit": git_commit(),
        "judge": {
            "model": config.model,
            "generation": config.generation,
            "rubric_version": JUDGE_RUBRIC_VERSION,
            "prompt_sha256": sha256_text(JUDGE_SYSTEM_PROMPT),
            "tool_sha256": sha256_json(JUDGE_TOOL),
            "inference": {
                "max_tokens": config.max_tokens,
                "thinking": config.thinking,
                "effort": config.effort,
                "timeout_s": config.timeout_s,
                "configured_sdk_max_retries": config.sdk_max_retries,
            },
        },
        "limits": {"max_calls": config.max_calls, "max_cost_usd": config.max_cost_usd, "scope": "all reports"},
        "settings": dataclasses.asdict(judge_st),
        "manifest": build_manifest(
            kind="judge_run",
            schema_version=JUDGE_REPORT_FORMAT,
            prompt=JUDGE_SYSTEM_PROMPT,
            tools=JUDGE_TOOL,
            pipeline={"name": "llm_judge"},
            settings=judge_st,
            generation=config.generation,
            model=config.model,
            sdk_max_retries=config.sdk_max_retries if live else NOT_APPLICABLE,
        ),
        "inputs": inputs,
        "transport": transport_record(config.generation, None, config.sdk_max_retries),
        "status": "running",
        "stopped": "",
        "results": [],
        "skipped": [{"report": c["report"], "id": c["id"], "reason": c["skip"]} for c in plan if c["skip"]],
        "not_run": [f"{c['report']}#{c['id']}" for c in plan if not c["skip"]],
        "est_cost_usd": 0.0,
        "note": "A judge is not ground truth; judge failures are not negative grades; costs are estimates.",
    }
    budget = InvocationBudget(config.max_calls)

    def persist() -> None:
        report["invocation_budget"] = {"limit": budget.limit, "used": budget.used, "remaining": budget.remaining}
        try:
            write_json_atomic(path, report)
        except OSError as exc:
            raise PersistenceError(
                f"the judge report could not be written to {path}: {exc}; no further invocation was made"
            ) from exc

    try:
        path = new_report_path(Path(out_dir), f"{report['created']}_{config.generation}_judge_run.json")
        write_json_atomic(path, report)
    except OSError as exc:
        raise PersistenceError(f"the report destination {out_dir} is not writable: {exc}; no model was called") from exc

    def record(c: dict[str, Any], recorder: RecordingClient, status: str, **fields: Any) -> None:
        entry = {"model_calls": recorder.calls, "result": {}, "refused_invocations": int(recorder.refused)}
        usage = question_usage(entry, prices, config.generation, report["transport"])
        report["results"].append(
            {
                "report": c["report"],
                "label": c["label"],
                "question_id": c["id"],
                "candidate_sha256": c["candidate_sha256"],
                "candidate_status": (c["answer"] or {}).get("status"),
                "status": status,
                "model_calls": recorder.calls,
                "usage": usage,
            }
            | fields
        )
        report["not_run"] = [k for k in report["not_run"] if k != f"{c['report']}#{c['id']}"]
        report["est_cost_usd"] = round(report["est_cost_usd"] + usage["est_cost_usd"], 6)

    pending: tuple[dict[str, Any], RecordingClient] | None = None
    try:
        for c in (c for c in plan if not c["skip"]):
            key = f"{c['report']}#{c['id']}"
            if budget.remaining <= 0:
                report["stopped"] = f"invocation limit {config.max_calls} reached before {key}"
                break
            request = judge_request(c["question"], c["answer"], c["evidence"], c["reference"])
            worst = (
                judge_st.estimate_cost(estimate_tokens(json.dumps(request, ensure_ascii=False)), config.max_tokens)
                if live
                else 0.0
            )
            if live and report["est_cost_usd"] + worst > config.max_cost_usd:
                report["stopped"] = f"estimated cost limit ${config.max_cost_usd} would be exceeded by {key}"
                break
            client = make_client()
            if live:
                observed = sdk_max_retries(client)
                report["transport"] = transport_record("live", observed, config.sdk_max_retries)
                if observed not in (None, 0):
                    report["stopped"], report["fatal"] = (
                        f"refused: live judging requires SDK retries 0; the client has max_retries={observed}",
                        True,
                    )
                    raise ClientConfigurationError(report["stopped"])
            recorder = RecordingClient(client, budget)
            pending = (c, recorder)
            try:
                result = judge_answer(recorder, c["id"], c["question"], c["answer"], c["evidence"], c["reference"])
            except Exception as exc:  # outside the provider call: an integration failure
                pending = None
                record(
                    c,
                    recorder,
                    "integration_failure",
                    error=f"{type(exc).__name__}: {exc}",
                    error_category="integration",
                )
                report["stopped"], report["fatal"] = f"integration failure on {key}: {type(exc).__name__}", True
                persist()
                break
            pending = None
            if recorder.refused:
                record(c, recorder, "refused", error=result.error, error_category="invocation_limit")
                report["stopped"], report["fatal"] = f"invocation limit {config.max_calls} reached on {key}", True
            else:
                category = {"verdict": None, "invalid_response": "invalid_response", "provider_failure": "provider"}[
                    result.status
                ]
                record(
                    c,
                    recorder,
                    result.status,
                    error=result.error,
                    error_category=category,
                    verdict=result.verdict.model_dump() if result.verdict else None,
                )
                if result.status == "provider_failure":
                    report["stopped"], report["fatal"] = f"provider failure on {key}: {result.error}", True
            persist()
            if report["stopped"]:
                break
        report["status"] = "stopped" if report["stopped"] else "complete"
    except BaseException as exc:
        if pending is not None:  # keep the running candidate's exchanges
            record(pending[0], pending[1], "interrupted", error=type(exc).__name__, error_category="interrupted")
        if not report["stopped"]:
            report["stopped"] = f"interrupted: {type(exc).__name__}: {exc}"
        report["status"] = "persistence_failed" if isinstance(exc, PersistenceError) else "interrupted"
        _finish(report, inputs, config, prices)
        if not isinstance(exc, PersistenceError):
            persist()
        raise
    _finish(report, inputs, config, prices)
    persist()
    return report, path


def _finish(
    report: dict[str, Any], inputs: list[dict[str, Any]], config: JudgeConfig, prices: dict[str, float]
) -> None:
    """Usage totals and the annotation sets (valid verdicts only, one set per input report)."""
    report["usage"] = run_usage([r["usage"] for r in report["results"]], prices)
    judge_id = f"{config.model} ({config.generation}, {JUDGE_RUBRIC_VERSION})"
    sets = []
    for i in inputs:
        verdicts = [
            JudgeResult(
                r["question_id"],
                "verdict",
                JudgeVerdict.model_validate(r["verdict"]),
                candidate_sha256=r["candidate_sha256"],
            )
            for r in report["results"]
            if r["report"] == i["report"] and r["status"] == "verdict"
        ]
        if verdicts:
            sets.append(as_annotation_set(verdicts, i["report"], i["label"], judge_id, i["report_sha256"]).model_dump())
    report["annotation_sets"] = sets
