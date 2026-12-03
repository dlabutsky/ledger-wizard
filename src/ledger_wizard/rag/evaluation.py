"""RAG evaluation runner: generate first, grade afterwards; replay and revalidate saved runs offline.

* Generation sees only each question's text and scenario. Reference fields (acceptable statuses, expected
  answers, expected sources) are loaded only after all generations finished, for grading.
* Every model call is recorded through ``RecordingClient``: the exact request (system prompt, messages,
  tools; never credentials or headers) and the raw response or exception.
* Before each question (not before each API call), a run stops if that question could exceed the call limit or,
  by a conservative *estimate* from the configured prices, the cost limit (live). It also stops on the first API
  exception, retrieval-infrastructure failure (``infrastructure_failure``) or model-integration failure (such as
  LangChain request construction or response conversion, which the recorder may not see); such stops are marked
  ``fatal``. Failed questions are never retried, and live clients make no automatic SDK retries
  (``sdk_max_retries`` = 0). The cost guard is an estimate, not a provider billing limit. Partial and failed
  runs are saved too.
* Reports go outside Git (``~/.ledgerwizard/rag_eval`` by default).
* ``replay`` re-runs retrieval and context construction with the *recorded* model responses (a scripted
  client, no API): it is an **exact reproduction** only if the rebuilt request equals the recorded one and the
  outcome, answer and citation verdicts are unchanged. A differing request means the inputs changed (prompt,
  documents, configuration, retrieval or context construction): a **diagnostic replay**, even if the final
  answer happens to match. "Exact" means request-and-result reproduction, not reproduction of the whole
  environment: changes that do not alter the request or the result (documents outside the supplied sources,
  inference settings, SDK or provider-side model versions) are recorded in the report but not compared.
  Since Checkpoint 13 each report carries a provenance manifest (``ledger_wizard.provenance``), and a replay also
  classifies the recorded manifest against the current one (verified compatible / incompatible / partially
  verifiable for older reports); that verdict is reported next to, not inside, the exact/diagnostic status.
* Both pipelines run through the same runner and report format: ``RunConfig.pipeline`` is ``standard``
  (``pipeline.ask``: one retrieval, one model call) or ``agentic`` (``agentic.ask_agentic``: model-directed
  searches, several calls). Every call of a question is recorded, and replay feeds them back in order.
  Reports without a ``pipeline`` field are Standard RAG reports. ``langgraph`` runs the LangGraph pipeline
  (``langgraph_agentic.ask_langgraph``) with the same prompt, tools, limits and report format; its recorded
  requests are LangChain's serialization, and its reports replay like the others.
* ``parity_report`` feeds the model responses recorded by a *native* agentic run through ChatAnthropic and the
  LangGraph graph (no API) and compares behaviour (answers, statuses, citation verdicts, searches, retrieved and
  delivered evidence, termination, counts) separately from request reproduction (LangChain serializes some
  blocks differently, so request payloads are compared as structurally identical JSON and, failing that, after
  the documented normalization; neither is a byte-identical HTTP request).
* ``run_comparison`` runs both pipelines under a normal (top-k 5) and a restricted (top-k 1) retrieval setting
  with the same model, retrieval mode, reranking and candidate depth, and saves the reports plus a summary. A
  previously recorded, compatible Standard RAG report can stand in for the normal standard run (not re-run).
  An API, model-integration or retrieval-infrastructure failure (``report["fatal"]``) stops the whole
  comparison, not only the current configuration.
* Call counts: ``api_calls`` (report) and ``llm_calls`` (grading) count *attempted* calls, i.e. recorded requests
  including failed ones; an agentic result's own ``llm_calls`` counts successful responses.
* Usage (Checkpoint 13): per-question tokens and estimated costs come from the recorded provider responses
  (``evals.usage``), so a response that a framework failed to convert is still counted and the run totals are the
  sum of the questions. In live runs an ``AttemptBudget`` refuses any model call beyond ``max_calls`` at the
  recording boundary, before it is sent.
* ``revalidate`` re-checks the saved citations against the saved sources and the current documents, without
  retrieval or models (diagnostic only).

Answer correctness and citation relevance are graded by annotations (``evals.annotations``) or, optionally, a judge
(``evals.judge``); the automatic grading here is structural (``evals.metrics``). Dataset loading, usage accounting,
metrics, annotations and the judge live in ``rag/evals``; this module keeps execution, recording, replay and parity.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from ledger_wizard.agent.llm import ModelClient, ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.provenance import build_manifest, compare_manifests, model_artifact
from ledger_wizard.rag.agentic import AGENT_SYSTEM_PROMPT, TOOLS, AgentConfig, ask_agentic
from ledger_wizard.rag.citations import check_citations
from ledger_wizard.rag.context import ContextPack, ContextSource
from ledger_wizard.rag.evals.dataset import (  # noqa: F401  (re-exported: the CLI and callers import them here)
    DATASET,
    REFERENCE_FIELDS,
    Question,
    load_questions,
    load_references,
)
from ledger_wizard.rag.evals.metrics import citation_state, grade
from ledger_wizard.rag.evals.usage import question_usage, report_prices, run_usage
from ledger_wizard.rag.generation import ANSWER_TOOL, SYSTEM_PROMPT, RagAnswer
from ledger_wizard.rag.pipeline import Generation, RagResult, ask
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import MODEL_NAME, MODEL_SOURCE, Embedder, default_cache_dir
from ledger_wizard.retrieval.rerank import Reranker

REPO = Path(__file__).resolve().parents[3]
REPORT_FORMAT = 3  # 3 adds manifest and usage (Checkpoint 13); formats 2 and earlier stay readable


def default_out_dir() -> Path:
    """``LEDGERWIZARD_EVAL_DIR`` or ``~/.ledgerwizard/rag_eval`` (outside Git)."""
    return Path(os.environ.get("LEDGERWIZARD_EVAL_DIR") or Path.home() / ".ledgerwizard" / "rag_eval")


@dataclass(frozen=True)
class RunConfig:
    mode: str = "hybrid"
    rerank: bool = True
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    context_budget: int = 3000
    generation: Generation = "mock"
    max_calls: int = 15  # API calls for the whole run (live)
    max_cost_usd: float = 0.10
    pipeline: str = "standard"  # "standard" (one retrieval, one call), "agentic" (native loop) or "langgraph"
    max_llm_calls: int = 6  # agentic only: per-question limits (see rag/agentic.py)
    max_searches: int = 5
    token_budget: int = 30_000
    sdk_max_retries: int = 0  # live evaluation never retries a call automatically


COMPARISON = {"normal": 5, "restricted": 1}  # retrieval setting -> top-k; everything else identical


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class AttemptLimitExceeded(RuntimeError):
    """A model call was refused before it was sent: the run's attempt limit is used up."""


class AttemptBudget:
    """The run's model-call limit, enforced where calls are observable (the recording boundary)."""

    def __init__(self, limit: int):
        self.limit, self.used = limit, 0

    def take(self) -> None:
        if self.used >= self.limit:
            raise AttemptLimitExceeded(f"attempt limit {self.limit} reached; the call was not sent")
        self.used += 1


class RecordingClient:
    """Wraps a model client and keeps each request (system, messages, tools) and raw response or exception. With a
    ``budget``, a call beyond the limit is refused before it reaches the inner client (``refused`` is set)."""

    def __init__(self, inner: ModelClient, budget: AttemptBudget | None = None):
        self.inner, self.model, self.calls, self.budget, self.refused = inner, inner.model, [], budget, False

    def create(self, *, system: str, messages: list, tools: list) -> Any:
        if self.budget is not None:
            try:
                self.budget.take()
            except AttemptLimitExceeded:
                self.refused = True
                raise
        record: dict[str, Any] = {"request": json.loads(json.dumps(
            {"system": system, "messages": messages, "tools": tools}, default=str))}
        self.calls.append(record)
        try:
            response = self.inner.create(system=system, messages=messages, tools=tools)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        record["response"] = response.model_dump(mode="json")
        return response


class ReplayClient:
    """Feeds recorded model calls back in order: a recorded response is returned, a recorded exception is raised
    again. Asking for more calls than were recorded raises (the replay diverged)."""

    def __init__(self, calls: list[dict[str, Any]], model: str):
        self.calls, self.model, self.used = calls, model, 0

    def create(self, **request: Any) -> Any:
        if self.used >= len(self.calls):
            raise RuntimeError("no recorded response left")
        call = self.calls[self.used]
        self.used += 1
        if "error" in call:
            raise RuntimeError(f"recorded failure: {call['error']}")
        r = call["response"]
        return ScriptedClient([{k: r[k] for k in ("content", "stop_reason", "usage")}], model=r["model"]).create()


def result_json(res: RagResult) -> dict[str, Any]:
    out = json.loads(json.dumps(dataclasses.asdict(res), default=lambda o: o.model_dump(mode="json")))
    return out | {"verified": res.verified, "citation_state": res.citation_state}


def _ask(client: QdrantClient, embedder: Embedder, reranker: Reranker | None, scenario: Scenario, question: str,
         config: dict[str, Any], settings: Settings, model_client: ModelClient, generation: Generation) -> RagResult:
    pipeline = config.get("pipeline", "standard")
    if pipeline in ("agentic", "langgraph"):
        agent = AgentConfig(config["max_llm_calls"], config["max_searches"], config["token_budget"],
                            config["context_budget"])
        run = ask_agentic
        if pipeline == "langgraph":  # imported here: Standard and native Agentic RAG never load the frameworks
            from ledger_wizard.rag.langgraph_agentic import ask_langgraph as run
        return run(client, embedder, scenario, question, mode=config["mode"],
                   reranker=reranker if config["rerank"] else None, top_k=config["top_k"],
                   candidates=config["candidates"], rrf_k=config.get("rrf_k", 60), agent=agent,
                   generation=generation, settings=settings, model_client=model_client)
    return ask(client, embedder, scenario, question, mode=config["mode"], reranker=reranker if config["rerank"]
               else None, top_k=config["top_k"], candidates=config["candidates"], rrf_k=config.get("rrf_k", 60),
               context_budget=config["context_budget"], generation=generation, settings=settings,
               model_client=model_client)


def infrastructure_failure(res: RagResult) -> bool:
    """Retrieval could not run (invalid settings, missing, stale or incompatible index, service error). Not an
    empty result, an abstention, or a BM25-only query without searchable terms (a property of the question)."""
    return res.outcome == "retrieval_failed" and "NoSearchableTermsError" not in res.error


def rag_manifest(config: dict[str, Any], settings: Settings, scenarios: list[Scenario], embedder: Any,
                 reranker: Any, dataset: Path | None = None, question_ids: list[str] | None = None,
                 model: str | None = None) -> dict[str, Any]:
    """The provenance manifest of a RAG run with ``config`` (see ``ledger_wizard.provenance``)."""
    pipeline = config.get("pipeline", "standard")
    agentic = pipeline in ("agentic", "langgraph")
    cache = default_cache_dir()
    embedding_name = getattr(embedder, "model_name", None) or config.get("embedding")
    reranker_name = (getattr(reranker, "model_name", None) or config.get("reranker")) if config.get("rerank") else None
    return build_manifest(
        kind="rag_eval", schema_version=REPORT_FORMAT, dataset=dataset, question_ids=question_ids,
        scenarios=scenarios, prompt=AGENT_SYSTEM_PROMPT if agentic else SYSTEM_PROMPT,
        tools=TOOLS if agentic else ANSWER_TOOL, pipeline={"name": pipeline}, settings=settings,
        generation=config.get("generation"), model=model,
        embedding=model_artifact(embedding_name, cache, MODEL_SOURCE if embedding_name == MODEL_NAME else None),
        reranker=model_artifact(reranker_name, cache),
        retrieval={k: config.get(k) for k in ("mode", "top_k", "candidates", "rrf_k", "context_budget")}
        | {"rerank": bool(config.get("rerank"))},
        chunking=dataclasses.asdict(ChunkingConfig()),
        agent={k: config.get(k) for k in ("max_llm_calls", "max_searches", "token_budget")} if agentic else None)


def recorded_manifest(report: dict[str, Any]) -> dict[str, Any]:
    """A report's own manifest, or, for reports written before manifests existed, only the facts the report itself
    recorded (marked ``legacy``). Nothing is filled in from the current code or environment."""
    if report.get("manifest"):
        return report["manifest"]
    cfg, st = report["config"], report["settings"]
    # 8.1 reports recorded ``rerank`` as the reranker's model name; later ones as a bool plus ``reranker``.
    reranker = cfg.get("reranker") or (cfg["rerank"] if isinstance(cfg.get("rerank"), str) else None)
    cfg = cfg | ({"rerank": bool(cfg["rerank"])} if "rerank" in cfg else {})
    describe = report.get("git_commit")
    agentic = cfg.get("pipeline", "standard") in ("agentic", "langgraph")
    return {"legacy": True, "recorded": {
        "git": {"describe": describe, "dirty": describe.endswith("-dirty") if describe else None},
        "dataset": {"sha256": report.get("dataset_sha256"), "question_ids": [q["id"] for q in report["questions"]]},
        "prompt_sha256": report.get("prompt_sha256"), "tools_sha256": report.get("tool_sha256"),
        "pipeline": {"name": cfg.get("pipeline", "standard")},
        "model": {"id": st.get("model"), "generation": cfg.get("generation"),
                  "inference": {k: st[k] for k in ("thinking", "effort", "max_tokens", "rag_timeout_s",
                                                   "rag_max_retries") if k in st}},
        "embedding": {"name": cfg["embedding"]} if cfg.get("embedding") else None,
        "reranker": {"name": reranker} if reranker and cfg.get("rerank") else None,
        "retrieval": {k: cfg[k] for k in ("mode", "top_k", "candidates", "rrf_k", "rerank", "context_budget")
                      if k in cfg},
        "agent": {k: cfg[k] for k in ("max_llm_calls", "max_searches", "token_budget") if k in cfg} if agentic
        else None,
        "pricing": {"prices": report_prices(st)},
    }}


def run_evaluation(
    client: QdrantClient, embedder: Embedder, reranker: Reranker | None, scenarios: dict[str, Scenario],
    questions: list[Question], config: RunConfig, settings: Settings, make_model_client: Any,
    dataset: Path, out_dir: Path, label: str = "",
) -> tuple[dict[str, Any], Path]:
    """Ask each question once; save the report (also when interrupted); grade only after generation."""
    cfg = dataclasses.asdict(config)
    agentic = config.pipeline in ("agentic", "langgraph")
    calls_per_question = config.max_llm_calls if agentic else 1
    # Conservative cost of one more question, checked before asking it (live only). Agentic: the token budget
    # is soft (one call may cross it), so allow one more full-context call on top of it.
    worst_question = 0.0 if config.generation != "live" else (
        settings.estimate_cost(config.token_budget + config.context_budget + 2500,
                               config.max_llm_calls * settings.max_tokens) if agentic
        else settings.estimate_cost(config.context_budget + 2500, settings.max_tokens))
    prompt, tools = (AGENT_SYSTEM_PROMPT, TOOLS) if agentic else (SYSTEM_PROMPT, ANSWER_TOOL)
    report: dict[str, Any] = {
        "format": REPORT_FORMAT, "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S"),
        "git_commit": git_commit(), "dataset_sha256": sha256(Path(dataset).read_text(encoding="utf-8")),
        "prompt_sha256": sha256(prompt), "tool_sha256": sha256(json.dumps(tools, sort_keys=True)),
        "settings": dataclasses.asdict(settings), "config": cfg | {
            "reranker": getattr(reranker, "model_name", None), "embedding": getattr(embedder, "model_name", None)},
        "manifest": rag_manifest(cfg, settings, list({q.scenario: scenarios[q.scenario] for q in questions}.values()),
                                 embedder, reranker, dataset, [q.id for q in questions]),
        "api_calls": 0, "total_estimated_cost_usd": 0.0, "stopped": "", "questions": [],
    }
    prices = report_prices(report["settings"])
    budget = AttemptBudget(config.max_calls) if config.generation == "live" else None
    name = f"{report['created']}_{label + '_' if label else ''}{config.generation}_rag_eval.json"
    path = Path(out_dir) / name
    try:
        for q in questions:
            if config.generation == "live" and report["api_calls"] + calls_per_question > config.max_calls:
                report["stopped"] = f"call limit {config.max_calls} reached before {q.id}"
                break
            if report["total_estimated_cost_usd"] + worst_question >= config.max_cost_usd:
                report["stopped"] = f"cost limit ${config.max_cost_usd} would be reached by {q.id}"
                break
            recorder = RecordingClient(make_model_client(), budget)
            res = _ask(client, embedder, reranker, scenarios[q.scenario], q.question, cfg, settings, recorder,
                       config.generation)  # only the question text reaches the pipeline
            entry = dataclasses.asdict(q) | {"result": result_json(res), "model_calls": recorder.calls}
            report["questions"].append(entry)
            report["api_calls"] += len(recorder.calls) if config.generation == "live" else 0
            # Usage of every recorded response counts, also one the pipeline failed to convert afterwards.
            usage = question_usage(entry, prices, config.generation)
            report["total_estimated_cost_usd"] = round(report["total_estimated_cost_usd"] + usage["est_cost_usd"], 6)
            if recorder.refused:
                report["stopped"], report["fatal"] = f"attempt limit {config.max_calls} reached on {q.id}", True
                break
            if any("error" in c for c in recorder.calls):
                report["stopped"], report["fatal"] = f"API error on {q.id}: {recorder.calls[-1]['error']}", True
                break
            if getattr(res, "termination", "") == "api_error":  # failed outside the recorded call (LangChain layer)
                report["stopped"], report["fatal"] = f"model integration error on {q.id}: {res.error}", True
                break
            if infrastructure_failure(res):
                report["stopped"], report["fatal"] = f"retrieval failure on {q.id}: {res.error}", True
                break
        report["grading"] = grade(report["questions"], load_references(dataset), prices,  # references only now
                                  config.generation)
        report["usage"] = run_usage([g["usage"] for g in report["grading"]["per_question"].values()], prices)
    except BaseException as exc:
        report["stopped"] = f"interrupted: {type(exc).__name__}: {exc}"
        raise
    finally:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report, path


def baseline_problems(report: dict[str, Any], config: RunConfig, settings: Settings,
                      questions: list[Question]) -> list[str]:
    """Why a recorded Standard RAG report cannot stand in for the normal standard run (empty = compatible):
    same questions, model and inference settings, retrieval configuration, prompt and answer tool."""
    rc, rs, problems = report["config"], report["settings"], []
    expected = {"mode": config.mode, "top_k": COMPARISON["normal"], "candidates": config.candidates,
                "context_budget": config.context_budget, "rrf_k": config.rrf_k}
    recorded = rc | {"rrf_k": rc.get("rrf_k", 60)}  # reports before 8.2 used the default RRF k
    problems += [f"config {k}: recorded {recorded.get(k)!r}, expected {v!r}"
                 for k, v in expected.items() if recorded.get(k) != v]
    if bool(rc.get("rerank")) != config.rerank:
        problems.append("config rerank differs")
    problems += [f"setting {k}: recorded {rs.get(k)!r}, now {getattr(settings, k)!r}"
                 for k in ("model", "thinking", "effort", "max_tokens") if rs.get(k) != getattr(settings, k)]
    if rc.get("pipeline", "standard") != "standard":
        problems.append("not a Standard RAG report")
    if [(e["id"], e["scenario"], e["question"]) for e in report["questions"]] != [
            (q.id, q.scenario, q.question) for q in questions]:
        problems.append("question set differs")
    tools = json.loads(json.dumps([ANSWER_TOOL]))
    for e in report["questions"]:
        gen = e["result"].get("generation") or {}
        if gen.get("mode") != config.generation:
            problems.append(f"{e['id']}: generation {gen.get('mode')!r}, expected {config.generation!r}")
        if any(c["request"]["system"] != SYSTEM_PROMPT or c["request"]["tools"] != tools for c in e["model_calls"]):
            problems.append(f"{e['id']}: recorded prompt or answer tool differs from the current Standard RAG")
    if report.get("stopped"):
        problems.append(f"the recorded run stopped: {report['stopped']}")
    return problems


def run_comparison(
    client: QdrantClient, embedder: Embedder, reranker: Reranker | None, scenarios: dict[str, Scenario],
    questions: list[Question], config: RunConfig, settings: Settings, make_model_client: Any,
    dataset: Path, out_dir: Path, baseline: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Standard vs. Agentic RAG under the normal and the restricted retrieval setting (``COMPARISON``): one
    ``run_evaluation`` report per configuration (same model, mode, reranking and candidates), plus a summary.

    ``baseline``: a previously recorded Standard RAG report used for the normal standard configuration instead of
    running it again; it must pass ``baseline_problems`` and is regraded with the current grader. The call and
    cost limits of ``config`` cover the new runs together. An API error ends the whole comparison: later
    configurations are not started. ``make_model_client(pipeline)`` builds the clients."""
    runs: list[dict[str, Any]] = []
    calls_left, cost_left, stopped = config.max_calls, config.max_cost_usd, ""
    recorded = json.loads(Path(baseline).read_text(encoding="utf-8")) if baseline else None
    if recorded is not None and (problems := baseline_problems(recorded, config, settings, questions)):
        raise ValueError("baseline report is not compatible: " + "; ".join(problems))
    baseline_provenance = None
    if recorded is not None:  # the stricter provenance check: incompatible facts refuse; missing ones are reported
        current = rag_manifest(dataclasses.asdict(dataclasses.replace(config, pipeline="standard",
                                                                      top_k=COMPARISON["normal"])),
                               settings, list({q.scenario: scenarios[q.scenario] for q in questions}.values()),
                               embedder, reranker, dataset, [q.id for q in questions])
        baseline_provenance = compare_manifests(recorded_manifest(recorded), current)
        if baseline_provenance["status"] == "incompatible":
            raise ValueError("baseline report is not compatible: " + "; ".join(
                f"{d['field']}: recorded {d['recorded']!r}, now {d['current']!r}"
                for d in baseline_provenance["differences"]))
    for setting, top_k in COMPARISON.items():
        for pipeline in ("standard", "agentic"):
            if stopped:
                runs.append({"setting": setting, "top_k": top_k, "pipeline": pipeline, "not_run": stopped})
                continue
            if recorded is not None and (setting, pipeline) == ("normal", "standard"):
                graded = grade(recorded["questions"], load_references(dataset), report_prices(recorded["settings"]),
                               "replay")
                runs.append({"setting": setting, "top_k": top_k, "pipeline": pipeline, "report": str(baseline),
                             "recorded_baseline": recorded.get("created"), "questions": len(recorded["questions"]),
                             "stopped": "", "summary": graded["summary"]})
                continue
            cfg = dataclasses.replace(config, pipeline=pipeline, top_k=top_k, max_calls=calls_left,
                                      max_cost_usd=cost_left)
            report, path = run_evaluation(client, embedder, reranker, scenarios, questions, cfg, settings,
                                          lambda p=pipeline: make_model_client(p), dataset, out_dir,
                                          label=f"{setting}_{pipeline}")
            calls_left -= report["api_calls"]
            cost_left = round(cost_left - report["total_estimated_cost_usd"], 6)
            runs.append({"setting": setting, "top_k": top_k, "pipeline": pipeline, "report": str(path),
                         "questions": len(report["questions"]), "stopped": report["stopped"],
                         "summary": report["grading"]["summary"]})
            if report.get("fatal"):  # API, model-integration or retrieval-infrastructure failure
                stopped = f"comparison stopped after a failure in {setting}/{pipeline}: {report['stopped']}"
    summary = {
        "format": REPORT_FORMAT, "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S"),
        "git_commit": git_commit(), "generation": config.generation, "model": settings.model,
        "shared": {k: v for k, v in dataclasses.asdict(config).items() if k not in ("pipeline", "top_k")},
        "stopped": stopped, "baseline": str(baseline) if baseline else None, "runs": runs,
        "baseline_provenance": baseline_provenance,
        "note": ("Same questions, model, retrieval mode, reranking and candidate depth; only the pipeline and "
                 "top-k differ. Agentic RAG may search several times, so it can accumulate more evidence than "
                 "one retrieval at the same top-k, at the cost of more calls and tokens. A small synthetic "
                 "dataset shows behaviour, not general superiority. Answer correctness and citation relevance "
                 "need manual review."),
    }
    path = Path(out_dir) / f"{summary['created']}_{config.generation}_rag_compare.json"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, path


def _verdicts(res: dict[str, Any]) -> dict[str, Any]:
    """Outcome, answer and every citation verdict: the individual checks, the answer-level problems (e.g. a missing
    required citation, which leaves the citation list empty) and the aggregate ``citation_state``. Reports saved
    before 8.2 have no ``citation_state``; it is derived from their saved checks (``citation_state``), never
    replaced by a current value."""
    return {"outcome": res["outcome"], "decided_by": res["decided_by"], "answer": res["answer"],
            "citation_state": citation_state(res), "citation_problems": list(res["citation_problems"]),
            "citations": [{k: c[k] for k in ("chunk_id", "quote", "verified", "problem", "doc_id", "char_start",
                                             "char_end")} for c in res["citations"]]}


def replay_report(
    report: dict[str, Any], client: QdrantClient, embedder: Embedder, reranker: Reranker | None,
    scenarios: dict[str, Scenario], settings: Settings,
) -> dict[str, Any]:
    """Re-run each saved question with its recorded model responses (fed back in order, no API); classify each
    as exact or not. Standard RAG makes one call per question, Agentic RAG several: each request is compared."""
    config = report["config"] | {"rerank": bool(report["config"].get("rerank"))}
    results = []
    for e in report["questions"]:
        recorded = e["model_calls"]
        info = e["result"].get("generation") or {}
        recorder = RecordingClient(ReplayClient(recorded, info.get("model", "none")))
        res = result_json(_ask(client, embedder, reranker, scenarios[e["scenario"]], e["question"], config,
                               settings, recorder, info.get("mode", "mock")))
        replayed = [c["request"] for c in recorder.calls]
        differences = []
        if not recorded and replayed:
            differences.append("the recorded run made no model call, the replay needed one")
        elif recorded and not replayed:
            differences.append("the replay made no model call (retrieval or context differ)")
        elif replayed[:len(recorded)] != [c["request"] for c in recorded][:len(replayed)]:
            differences.append("model request differs (prompt, tools, question or sources changed)")
        elif len(replayed) != len(recorded):
            differences.append(f"number of model calls differs (recorded {len(recorded)}, replayed {len(replayed)})")
        before, after = _verdicts(e["result"]), _verdicts(res)
        changed = [k for k in before if before[k] != after[k]]
        if changed:
            differences.append(f"result differs: {', '.join(changed)}")
        request_same = not differences or all(d.startswith("result differs") for d in differences)
        status = "exact" if not differences else ("not_reproduced" if request_same else "diagnostic")
        results.append({"id": e["id"], "status": status, "differences": differences, "replayed_result": res})
    counts = {s: sum(r["status"] == s for r in results) for s in ("exact", "diagnostic", "not_reproduced")}
    current = rag_manifest(config, settings, list({e["scenario"]: scenarios[e["scenario"]]
                                                   for e in report["questions"]}.values()), embedder, reranker)
    recorded_usage = grade(report["questions"], {e["id"]: {"acceptable_statuses": [], "expected_sources": []}
                                                 for e in report["questions"]}, report_prices(report["settings"]),
                           "replay")
    return {"replayed": len(results), "counts": counts, "questions": results,
            "provenance": compare_manifests(recorded_manifest(report), current),
            "usage": run_usage([g["usage"] for g in recorded_usage["per_question"].values()],
                               report_prices(report["settings"])) | {"incurred_now_usd": 0.0},
            "note": "exact = identical model request and identical outcome, answer and citation verdicts (individual "
                    "checks, answer-level citation problems and the aggregate citation_state)"}


DIRECT_CALLER = {"type": "direct"}


def normalize_request(request: dict[str, Any]) -> dict[str, Any]:
    """A request payload with exactly LangChain's two documented serialization differences removed, for comparison
    only: the ``caller: {"type": "direct"}`` field it echoes on a resent assistant ``tool_use`` block, and an
    assistant turn of a single text block sent as a plain string. Any other ``caller`` value or extra field stays,
    so it shows up as a request difference."""
    messages = []
    for m in request["messages"]:
        content = m["content"]
        if m["role"] == "assistant":
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            content = [{k: v for k, v in b.items() if not (k == "caller" and b.get("type") == "tool_use"
                                                           and v == DIRECT_CALLER)} for b in blocks]
        messages.append({"role": m["role"], "content": content})
    return {"system": request["system"], "messages": messages, "tools": request["tools"]}


def _behaviour(res: dict[str, Any]) -> dict[str, Any]:
    """What a pipeline did, independent of how requests were serialized."""
    return _verdicts(res) | {
        "termination": res.get("termination"), "llm_calls": res.get("llm_calls"), "tool_calls": res.get("tool_calls"),
        "searches": [{k: s[k] for k in ("number", "llm_call", "query", "doc_type", "status", "repeat_of", "delivered",
                                        "already_provided", "omitted_for_budget")}
                     | {"undelivered": s.get("undelivered", [])}  # reports before 9.2 had none
                     | {"hits": [(h["hit"]["doc_id"], h["hit"]["chunk_index"], h["rank"])
                                 for h in (s["retrieval"] or {}).get("hits", [])]}
                     for s in res.get("searches") or []],
        "delivered": [(s["label"], s["chunk_id"], s["char_start"], s["char_end"]) for s in res["context"]["sources"]],
        "undelivered": [s["chunk_id"] for s in res.get("undelivered") or []],
    }


def parity_report(
    report: dict[str, Any], client: QdrantClient, embedder: Embedder, reranker: Reranker | None,
    scenarios: dict[str, Scenario], settings: Settings,
) -> dict[str, Any]:
    """Run a native Agentic RAG report's recorded model responses through the LangGraph pipeline (offline).

    Per question: ``behaviour`` is ``parity`` when answer, status, citation verdicts, every search (query, filter,
    status, hits, new/already-shown/omitted/undelivered evidence), delivered evidence, termination and call counts
    match the recording. ``requests`` compares the recorded request payloads (system, messages, tools) as parsed
    JSON: ``structurally_identical`` (equal JSON values; key order and HTTP bytes are not compared),
    ``equal_after_documented_normalization`` (only the differences ``normalize_request`` removes) or ``different``. Tool schemas
    and the system prompt are compared on their own. The native replay contract (``replay_report``) is unchanged."""
    if report["config"].get("pipeline") != "agentic":
        raise ValueError("parity needs a native Agentic RAG report (config.pipeline == 'agentic')")
    config = report["config"] | {"rerank": bool(report["config"].get("rerank")), "pipeline": "langgraph"}
    results = []
    for e in report["questions"]:
        recorded = e["model_calls"]
        info = e["result"].get("generation") or {}
        recorder = RecordingClient(ReplayClient(recorded, info.get("model", "none")))
        res = _ask(client, embedder, reranker, scenarios[e["scenario"]], e["question"], config, settings, recorder,
                   info.get("mode", "mock"))
        replayed = result_json(res)
        before, after = _behaviour(e["result"]), _behaviour(replayed)
        native = [c["request"] for c in recorded]
        graph = [c["request"] for c in recorder.calls]
        if graph == native:
            requests = "structurally_identical"
        elif [normalize_request(r) for r in graph] == [normalize_request(r) for r in native]:
            requests = "equal_after_documented_normalization"
        else:
            requests = "different"
        results.append({
            "id": e["id"], "behaviour": "parity" if before == after else "different",
            "behaviour_differences": [k for k in before if before[k] != after[k]], "requests": requests,
            "tools_identical": all(r["tools"] == native[0]["tools"] for r in graph) if native else not graph,
            "system_identical": all(r["system"] == native[0]["system"] for r in graph) if native else not graph,
            "model_calls": [len(native), len(graph)], "events": [ev["node"] for ev in res.events],
        })
    counts = {"behavioural_parity": sum(r["behaviour"] == "parity" for r in results),
              "requests_structurally_identical": sum(r["requests"] == "structurally_identical" for r in results),
              "requests_equal_after_documented_normalization": sum(
                  r["requests"] == "equal_after_documented_normalization" for r in results),
              "requests_different": sum(r["requests"] == "different" for r in results)}
    return {"compared": len(results), "counts": counts, "questions": results,
            "note": "behavioural parity is not request reproduction: LangChain serializes some request blocks "
                    "differently (see normalize_request); no API call was made"}


def revalidate_report(report: dict[str, Any], scenarios: dict[str, Scenario]) -> dict[str, Any]:
    """Re-check saved citations against the saved sources and the current documents (diagnostic)."""
    results = []
    for e in report["questions"]:
        res = e["result"]
        if not res.get("answer") or res.get("decided_by") != "model":
            results.append({"id": e["id"], "changed": False, "note": "no model answer to check"})
            continue
        pack = ContextPack(sources=[ContextSource(s["label"], s["chunk_id"], s["doc_id"], s["doc_type"],
                                                  s["char_start"], s["char_end"], s["text"], s["rank"])
                                    for s in res["context"]["sources"]])
        checks, problems = check_citations(RagAnswer.model_validate(res["answer"]), pack, scenarios[e["scenario"]])
        now = [(c.chunk_id, c.verified, c.problem) for c in checks]
        before = [(c["chunk_id"], c["verified"], c["problem"]) for c in res["citations"]]
        results.append({"id": e["id"], "changed": now != before, "citation_problems": problems,
                        "verified_now": [c.verified for c in checks]})
    return {"revalidated": len(results), "changed": [r["id"] for r in results if r["changed"]],
            "questions": results}
