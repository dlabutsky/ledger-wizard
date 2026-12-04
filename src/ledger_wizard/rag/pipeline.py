"""The RAG pipeline: question -> retrieve -> context -> one generation call -> citation checks -> result.

Outcomes:
* ``answered`` / ``insufficient_evidence`` / ``conflicting_evidence``: decided by the model, or by the
  pipeline itself (``decided_by="pipeline"``) when no source was retrieved or none fit the budget, in
  which case no model call is made;
* ``retrieval_failed``: retrieval raised (not indexed, stale or incompatible index, server error, a BM25
  query without searchable terms ...); no model call;
* ``generation_failed``: the model call raised, was cut off, or did not return one valid structured answer.

Only the question and the selected sources reach the model: never the whole corpus, other scenarios,
expected answers or evaluation data. The pipeline never touches the accounting ledger.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from qdrant_client import QdrantClient

from ledger_wizard import telemetry
from ledger_wizard.agent.llm import LiveClient, ModelClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.citations import CitationCheck, check_citations
from ledger_wizard.rag.context import DEFAULT_CONTEXT_BUDGET, ContextPack, build_context, estimate_tokens
from ledger_wizard.rag.generation import (
    ANSWER_TOOL,
    SYSTEM_PROMPT,
    ExtractiveMockClient,
    RagAnswer,
    parse_answer,
    user_message,
)
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.rerank import Reranker
from ledger_wizard.retrieval.search import DEFAULT_CANDIDATES, DEFAULT_RRF_K, Mode, RetrievalResult, retrieve
from ledger_wizard.retrieval.store import COLLECTION

Generation = Literal["mock", "live"]
Outcome = Literal["answered", "insufficient_evidence", "conflicting_evidence", "retrieval_failed", "generation_failed"]
DEFAULT_MODE: Mode = "hybrid"  # with reranking, when a reranker is passed
DEFAULT_TOP_K = 5
MOCK_MODEL = ExtractiveMockClient.model


@dataclass
class GenerationInfo:
    mode: Generation
    model: str
    input_tokens: int = 0  # from the API response (exact); 0 for the offline mock
    output_tokens: int = 0
    est_cost_usd: float = 0.0
    latency_ms: float = 0.0
    stop_reason: str | None = None


@dataclass
class RagResult:
    question: str
    scenario: str
    mode: Mode
    reranked: bool
    outcome: Outcome
    decided_by: Literal["model", "pipeline", "error"]
    answer: RagAnswer | None = None
    citations: list[CitationCheck] = field(default_factory=list)
    citation_problems: list[str] = field(default_factory=list)
    retrieval: RetrievalResult | None = None
    context: ContextPack | None = None
    generation: GenerationInfo | None = None
    prompt_estimated_tokens: int = 0  # estimate of the whole request (system prompt, tool schema, question, sources)
    error: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)  # retrieval, generation, total

    @property
    def verified(self) -> bool:
        """Structurally verified: a model answer whose citations all passed the deterministic checks."""
        return self.decided_by == "model" and not self.citation_problems

    @property
    def citation_state(self) -> Literal["verified", "no_citations", "failed", "not_applicable"]:
        """``verified``: at least one citation, all passed; ``no_citations``: a citation-free abstention (nothing
        to verify); ``failed``: a citation failed or a required one is missing; ``not_applicable``: no model answer."""
        if self.decided_by != "model":
            return "not_applicable"
        if self.citation_problems:
            return "failed"
        return "verified" if self.citations else "no_citations"


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 2)


def _ask_attributes(result: RagResult, *args: Any, **kwargs: Any) -> dict[str, Any]:
    gen = result.generation
    return {
        "ledgerwizard__outcome": result.outcome,
        "ledgerwizard__decided_by": result.decided_by,
        "ledgerwizard__citation_state": result.citation_state,
        "gen_ai__request__model": gen.model if gen else None,
        "gen_ai__usage__input_tokens": gen.input_tokens if gen else None,
        "gen_ai__usage__output_tokens": gen.output_tokens if gen else None,
        "ledgerwizard__est_cost_usd": gen.est_cost_usd if gen else None,
        "error_type": result.outcome if result.outcome.endswith("_failed") else None,
    }


@telemetry.instrument(
    "invoke_workflow standard_rag",
    start=lambda *a, **k: {
        "gen_ai__operation__name": "invoke_workflow",
        "ledgerwizard__pipeline": "standard",
        "ledgerwizard__retrieval__mode": k.get("mode", DEFAULT_MODE),
        "ledgerwizard__retrieval__top_k": k.get("top_k", DEFAULT_TOP_K),
        "ledgerwizard__generation": k.get("generation", "mock"),
    },
    end=_ask_attributes,
)
def ask(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    question: str,
    *,
    mode: Mode = DEFAULT_MODE,
    reranker: Reranker | None = None,
    top_k: int = DEFAULT_TOP_K,
    candidates: int = DEFAULT_CANDIDATES,
    rrf_k: int = DEFAULT_RRF_K,
    doc_type: str | None = None,
    context_budget: int = DEFAULT_CONTEXT_BUDGET,
    generation: Generation = "mock",
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> RagResult:
    """Answer one question from one scenario's documents. ``generation="mock"`` never calls an API;
    ``"live"`` makes exactly one model call (``model_client`` overrides the client, e.g. in tests or replay).

    Settings default to ``Settings.from_env()``. Live calls use ``rag_timeout_s`` and ``rag_max_retries``
    (default 60 s, no automatic SDK retries). ``LEDGERWIZARD_MODE`` is not consulted: it selects mock or live
    for the accounting agent only; RAG live generation needs the caller's explicit choice (UI consent, CLI flag).
    """
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    result = RagResult(
        question=question,
        scenario=scenario.name,
        mode=mode,
        reranked=reranker is not None,
        outcome="retrieval_failed",
        decided_by="error",
    )
    try:
        with telemetry.retrieval_span(
            "local", ledgerwizard__retrieval__mode=mode, ledgerwizard__retrieval__top_k=top_k
        ) as found:
            result.retrieval = retrieve(
                client,
                embedder,
                scenario,
                question,
                mode,
                top_k,
                candidates,
                doc_type,
                reranker,
                rrf_k,
                chunking,
                collection,
            )
            telemetry.record_retrieval(found, result.retrieval)
    except Exception as exc:
        result.error = f"retrieval failed: {type(exc).__name__}: {exc}"
        result.timings_ms = {"retrieval": _ms(started), "total": _ms(started)}
        return result
    result.timings_ms["retrieval"] = _ms(started)
    pack = result.context = build_context(result.retrieval.hits, scenario, context_budget)

    if not pack.sources:
        why = "No source was retrieved" if not result.retrieval.hits else "No retrieved source fits the context budget"
        result.outcome, result.decided_by = "insufficient_evidence", "pipeline"
        result.answer = RagAnswer(
            status="insufficient_evidence", answer=f"{why}; no model call was made.", citations=[]
        )
        result.timings_ms["total"] = _ms(started)
        return result

    message = user_message(question, pack)
    result.prompt_estimated_tokens = estimate_tokens(SYSTEM_PROMPT + json.dumps(ANSWER_TOOL) + message)
    t = time.perf_counter()
    try:
        if model_client is None:
            model_client = (
                ExtractiveMockClient()
                if generation == "mock"
                else LiveClient(settings, timeout_s=settings.rag_timeout_s, max_retries=settings.rag_max_retries)
            )
        info = result.generation = GenerationInfo(mode=generation, model=model_client.model)
        response = telemetry.traced_client(model_client, generation).create(
            system=SYSTEM_PROMPT, messages=[{"role": "user", "content": message}], tools=[ANSWER_TOOL]
        )
    except Exception as exc:
        result.outcome = "generation_failed"
        result.error = f"generation failed: {type(exc).__name__}: {exc}"
        result.timings_ms |= {"generation": _ms(t), "total": _ms(started)}
        return result
    info.latency_ms = _ms(t)
    info.input_tokens, info.output_tokens = response.usage.input_tokens, response.usage.output_tokens
    info.est_cost_usd = settings.estimate_cost(info.input_tokens, info.output_tokens)
    info.stop_reason = response.stop_reason
    result.timings_ms["generation"] = info.latency_ms

    answer, problem = parse_answer(response)
    if answer is None:
        result.outcome, result.error = "generation_failed", f"generation failed: {problem}"
    else:
        result.answer, result.outcome, result.decided_by = answer, answer.status, "model"
        with telemetry.span("validate answer", ledgerwizard__citations=len(answer.citations)) as check:
            result.citations, result.citation_problems = check_citations(answer, pack, scenario)
            telemetry.set_attributes(check, ledgerwizard__citation_state=result.citation_state)
    result.timings_ms["total"] = _ms(started)
    return result
