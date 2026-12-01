"""RAG evaluation runner: generate first, grade afterwards; replay and revalidate saved runs offline.

* Generation sees only each question's text and scenario. Reference fields (acceptable statuses, expected
  answers, expected sources) are loaded only after all generations finished, for grading.
* Every model call is recorded through ``RecordingClient``: the exact request (system prompt, messages,
  tools; never credentials or headers) and the raw response or exception.
* A run stops before a call that would exceed the call limit or, conservatively, the cost limit (live), and
  on the first API exception. Partial and failed runs are saved too.
* Reports go outside Git (``~/.ledgerwizard/rag_eval`` by default).
* ``replay`` re-runs retrieval and context construction with the *recorded* model responses (a scripted
  client, no API): it is an **exact reproduction** only if the rebuilt request equals the recorded one and the
  outcome, answer and citation verdicts are unchanged. A differing request means the inputs changed (prompt,
  documents, configuration, retrieval or context construction): a **diagnostic replay**, even if the final
  answer happens to match. "Exact" means request-and-result reproduction, not reproduction of the whole
  environment: changes that do not alter the request or the result (documents outside the supplied sources,
  inference settings, SDK or provider-side model versions) are recorded in the report but not compared.
  Comprehensive provenance checks are deferred to the Evals and Observability checkpoint.
* ``revalidate`` re-checks the saved citations against the saved sources and the current documents, without
  retrieval or models (diagnostic only).

Answer correctness and citation relevance are graded by a human; the automatic grading here is structural.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from ledger_wizard.agent.llm import ModelClient, ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.citations import check_citations
from ledger_wizard.rag.context import ContextPack, ContextSource
from ledger_wizard.rag.generation import ANSWER_TOOL, SYSTEM_PROMPT, RagAnswer
from ledger_wizard.rag.pipeline import Generation, RagResult, ask
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.rerank import Reranker

REPO = Path(__file__).resolve().parents[3]
DATASET = REPO / "evaluation" / "rag_questions.json"
REPORT_FORMAT = 2
REFERENCE_FIELDS = ("acceptable_statuses", "expected_answer", "expected_sources")


def default_out_dir() -> Path:
    return Path.home() / ".ledgerwizard" / "rag_eval"


@dataclass(frozen=True)
class Question:
    id: str
    scenario: str
    category: str
    question: str


@dataclass(frozen=True)
class RunConfig:
    mode: str = "hybrid"
    rerank: bool = True
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    context_budget: int = 3000
    generation: Generation = "mock"
    max_calls: int = 15
    max_cost_usd: float = 0.10


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_questions(path: Path = DATASET) -> list[Question]:
    """Only what generation may see: id, scenario, category and the question text."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return [Question(q["id"], q["scenario"], q["category"], q["question"]) for q in raw]


def load_references(path: Path = DATASET) -> dict[str, dict[str, Any]]:
    """Reference fields for grading; call only after generation."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return {q["id"]: {k: q[k] for k in REFERENCE_FIELDS} for q in raw}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RecordingClient:
    """Wraps a model client and keeps each request (system, messages, tools) and raw response or exception."""

    def __init__(self, inner: ModelClient):
        self.inner, self.model, self.calls = inner, inner.model, []

    def create(self, *, system: str, messages: list, tools: list) -> Any:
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


class RaisingClient:
    """Replays a recorded exception."""

    def __init__(self, model: str, error: str):
        self.model, self.error = model, error

    def create(self, **request: Any) -> Any:
        raise RuntimeError(f"recorded failure: {self.error}")


def result_json(res: RagResult) -> dict[str, Any]:
    out = json.loads(json.dumps(dataclasses.asdict(res), default=lambda o: o.model_dump(mode="json")))
    return out | {"verified": res.verified, "citation_state": res.citation_state}


def _ask(client: QdrantClient, embedder: Embedder, reranker: Reranker | None, scenario: Scenario, question: str,
         config: dict[str, Any], settings: Settings, model_client: ModelClient, generation: Generation) -> RagResult:
    return ask(client, embedder, scenario, question, mode=config["mode"], reranker=reranker if config["rerank"]
               else None, top_k=config["top_k"], candidates=config["candidates"], rrf_k=config.get("rrf_k", 60),
               context_budget=config["context_budget"], generation=generation, settings=settings,
               model_client=model_client)


def grade(entries: list[dict[str, Any]], references: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Structural grading after generation. Answer correctness and citation relevance stay with a human."""
    per_question = {}
    for e in entries:
        ref, res = references[e["id"]], e["result"]
        retrieved = {h["hit"]["doc_id"] for h in (res.get("retrieval") or {}).get("hits", [])}
        in_context = {s["doc_id"] for s in (res.get("context") or {}).get("sources", [])}
        needed = set(ref["expected_sources"])
        status = (res.get("answer") or {}).get("status")
        per_question[e["id"]] = {
            "status": status, "status_acceptable": status in ref["acceptable_statuses"],
            "required_sources_retrieved": needed <= retrieved, "required_sources_in_context": needed <= in_context,
            "citation_state": res["citation_state"], "outcome": res["outcome"],
        }
    states = [g["citation_state"] for g in per_question.values()]
    return {"per_question": per_question, "summary": {
        "questions": len(per_question),
        "status_acceptable": sum(g["status_acceptable"] for g in per_question.values()),
        "required_sources_retrieved": sum(g["required_sources_retrieved"] for g in per_question.values()),
        "required_sources_in_context": sum(g["required_sources_in_context"] for g in per_question.values()),
        "citations_all_verified": states.count("verified"), "citation_free_abstentions": states.count("no_citations"),
        "citations_failed": states.count("failed"), "no_model_answer": states.count("not_applicable"),
        "answer_correctness": "manual review required"}}


def run_evaluation(
    client: QdrantClient, embedder: Embedder, reranker: Reranker | None, scenarios: dict[str, Scenario],
    questions: list[Question], config: RunConfig, settings: Settings, make_model_client: Any,
    dataset: Path, out_dir: Path,
) -> tuple[dict[str, Any], Path]:
    """Ask each question once; save the report (also when interrupted); grade only after generation."""
    cfg = dataclasses.asdict(config)
    worst_call = (settings.estimate_cost(config.context_budget + 2500, settings.max_tokens)
                  if config.generation == "live" else 0.0)
    report: dict[str, Any] = {
        "format": REPORT_FORMAT, "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S"),
        "git_commit": git_commit(), "dataset_sha256": sha256(Path(dataset).read_text(encoding="utf-8")),
        "prompt_sha256": sha256(SYSTEM_PROMPT), "tool_sha256": sha256(json.dumps(ANSWER_TOOL, sort_keys=True)),
        "settings": dataclasses.asdict(settings), "config": cfg | {
            "reranker": getattr(reranker, "model_name", None), "embedding": getattr(embedder, "model_name", None)},
        "api_calls": 0, "total_estimated_cost_usd": 0.0, "stopped": "", "questions": [],
    }
    path = Path(out_dir) / f"{report['created']}_{config.generation}_rag_eval.json"
    try:
        for q in questions:
            if config.generation == "live" and report["api_calls"] >= config.max_calls:
                report["stopped"] = f"call limit {config.max_calls} reached before {q.id}"
                break
            if report["total_estimated_cost_usd"] + worst_call >= config.max_cost_usd:
                report["stopped"] = f"cost limit ${config.max_cost_usd} would be reached by {q.id}"
                break
            recorder = RecordingClient(make_model_client())
            res = _ask(client, embedder, reranker, scenarios[q.scenario], q.question, cfg, settings, recorder,
                       config.generation)  # only the question text reaches the pipeline
            report["questions"].append(dataclasses.asdict(q) | {"result": result_json(res),
                                                                "model_calls": recorder.calls})
            report["api_calls"] += len(recorder.calls) if config.generation == "live" else 0
            report["total_estimated_cost_usd"] = round(
                report["total_estimated_cost_usd"] + (res.generation.est_cost_usd if res.generation else 0.0), 6)
            if any("error" in c for c in recorder.calls):
                report["stopped"] = f"API error on {q.id}: {recorder.calls[-1]['error']}"
                break
        report["grading"] = grade(report["questions"], load_references(dataset))  # references only now
    except BaseException as exc:
        report["stopped"] = f"interrupted: {type(exc).__name__}: {exc}"
        raise
    finally:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report, path


def _verdicts(res: dict[str, Any]) -> dict[str, Any]:
    return {"outcome": res["outcome"], "decided_by": res["decided_by"], "answer": res["answer"],
            "citations": [{k: c[k] for k in ("chunk_id", "quote", "verified", "problem", "doc_id", "char_start",
                                             "char_end")} for c in res["citations"]]}


def replay_report(
    report: dict[str, Any], client: QdrantClient, embedder: Embedder, reranker: Reranker | None,
    scenarios: dict[str, Scenario], settings: Settings,
) -> dict[str, Any]:
    """Re-run each saved question with its recorded model response; classify each as exact or not."""
    config = report["config"] | {"rerank": bool(report["config"].get("rerank"))}
    results = []
    for e in report["questions"]:
        recorded = e["model_calls"][0] if e["model_calls"] else None
        if recorded is None:
            inner: ModelClient = RaisingClient("none", "the recorded run made no model call")
        elif "error" in recorded:
            inner = RaisingClient(e["result"]["generation"]["model"], recorded["error"])
        else:
            r = recorded["response"]
            inner = ScriptedClient([{k: r[k] for k in ("content", "stop_reason", "usage")}], model=r["model"])
        recorder = RecordingClient(inner)
        generation = (e["result"].get("generation") or {}).get("mode", "mock")
        res = result_json(_ask(client, embedder, reranker, scenarios[e["scenario"]], e["question"], config,
                               settings, recorder, generation))
        differences = []
        if recorded is None and recorder.calls:
            differences.append("the recorded run made no model call, the replay needed one")
        elif recorded is not None and not recorder.calls:
            differences.append("the replay made no model call (retrieval or context differ)")
        elif recorded is not None and recorder.calls[0]["request"] != recorded["request"]:
            differences.append("model request differs (prompt, tools, question or sources changed)")
        before, after = _verdicts(e["result"]), _verdicts(res)
        changed = [k for k in before if before[k] != after[k]]
        if changed:
            differences.append(f"result differs: {', '.join(changed)}")
        request_same = not differences or all(d.startswith("result differs") for d in differences)
        status = "exact" if not differences else ("not_reproduced" if request_same else "diagnostic")
        results.append({"id": e["id"], "status": status, "differences": differences, "replayed_result": res})
    counts = {s: sum(r["status"] == s for r in results) for s in ("exact", "diagnostic", "not_reproduced")}
    return {"replayed": len(results), "counts": counts, "questions": results,
            "note": "exact = identical model request and identical outcome, answer and citation verdicts"}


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
