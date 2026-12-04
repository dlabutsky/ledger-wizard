"""One entry point for dense, BM25 and hybrid retrieval, with optional cross-encoder reranking.

    dense   ─┐                       (candidates per retriever)
             ├─► RRF fusion (hybrid) ─► candidate set ─► [rerank] ─► final top-k
    bm25    ─┘

* Candidate depth (how many chunks each retriever returns and the reranker reads) is separate from
  the final top-k.
* Hybrid search fuses *ranks*, never raw scores: cosine similarity (-1..1) and BM25 (unbounded,
  corpus-dependent) are on incomparable scales. Reciprocal Rank Fusion:
  ``RRF(chunk) = Σ_retrievers 1 / (k + rank)``, with a missing chunk contributing 0.
* Chunks are deduplicated by chunk identity (``SearchHit.chunk_id`` = the Qdrant point id).
* Each result keeps its component ranks and scores, so the fusion can be explained.
* Scope, compatibility and freshness are enforced by ``search_documents`` / ``load_chunks`` for
  every mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import QdrantClient

from ledger_wizard import telemetry
from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.lexical import NoSearchableTermsError, bm25_search
from ledger_wizard.retrieval.rerank import Reranker
from ledger_wizard.retrieval.store import (
    COLLECTION,
    MAX_TOP_K,
    SearchHit,
    load_chunks,
    require_current_index,
    search_documents,
)

Mode = Literal["dense", "bm25", "hybrid"]
MODES: tuple[Mode, ...] = ("dense", "bm25", "hybrid")
DEFAULT_MODE: Mode = "hybrid"
DEFAULT_TOP_K = 5
DEFAULT_RRF_K = 60  # the constant from Cormack et al. (2009); dampens the weight of top ranks
DEFAULT_CANDIDATES = 20


@dataclass(frozen=True)
class RetrievalSettings:
    """How a RAG pipeline retrieves: the one source of the retrieval defaults. Pure configuration."""

    mode: Mode = DEFAULT_MODE
    top_k: int = DEFAULT_TOP_K
    candidates: int = DEFAULT_CANDIDATES
    rrf_k: int = DEFAULT_RRF_K
    chunking: ChunkingConfig = ChunkingConfig()
    collection: str = COLLECTION


@dataclass(frozen=True)
class Retrieval:
    """Local retrieval for one run: the runtime services (Qdrant client, embedder and, when results are reranked,
    the reranker) and the settings they serve. Immutable; it holds no execution state. ``reranker_name`` is what a
    run reports and what an MCP backend must serve (a backend run may pass the name instead of a model object)."""

    client: QdrantClient
    embedder: Embedder
    reranker: Reranker | None = None
    settings: RetrievalSettings = RetrievalSettings()

    @property
    def reranker_name(self) -> str | None:
        return getattr(self.reranker, "model_name", self.reranker)


@dataclass(frozen=True)
class RankedHit:
    hit: SearchHit  # chunk data (text, offsets); ``hit.score`` is the score of the retriever it came from
    rank: int  # final 1-based rank
    score: float  # the score that decided the final order: rerank logit, RRF, cosine or BM25
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    mode: Mode
    reranked: bool
    hits: list[RankedHit]
    candidates: int  # size of the candidate set that was fused / reranked
    # dense, bm25, retrieval, rerank, total: time inside retrieve(); loading a model before the call is not included
    timings_ms: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)  # e.g. a retriever that had nothing to match


def rrf_scores(rankings: list[list[str]], k: int = DEFAULT_RRF_K) -> dict[str, float]:
    """Reciprocal Rank Fusion over ranked lists of chunk ids (best first, ranks start at 1).
    A chunk repeated within one list counts once, at its best rank."""
    if k < 1:
        raise ValueError("the RRF constant k must be at least 1")
    fused: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, cid in enumerate(ranking, 1):
            if cid not in seen:
                seen.add(cid)
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
    return fused


def _ms(start: float) -> float:
    return round(1000 * (time.perf_counter() - start), 2)


def validate_settings(mode: str, top_k: int, candidates: int, rrf_k: int = DEFAULT_RRF_K) -> None:
    """Raise ValueError for a retrieval configuration ``retrieve`` cannot run (checked before any search)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if not 1 <= top_k <= candidates <= MAX_TOP_K:
        raise ValueError(f"require 1 <= top_k <= candidates <= {MAX_TOP_K}")
    if mode == "hybrid" and rrf_k < 1:
        raise ValueError("the RRF constant k must be at least 1")


def preflight(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    mode: Mode = DEFAULT_MODE,
    top_k: int = DEFAULT_TOP_K,
    candidates: int = DEFAULT_CANDIDATES,
    rrf_k: int = DEFAULT_RRF_K,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> None:
    """Check that retrieval can run, without running a query: the settings, and the scenario's index (present,
    compatible, fresh; ``require_current_index``). Never reindexes or loads a model. Every search still repeats the
    index checks, because the index can change after a successful preflight."""
    validate_settings(mode, top_k, candidates, rrf_k)
    require_current_index(client, embedder, scenario, chunking, collection)


def retrieve(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    query: str,
    mode: Mode = DEFAULT_MODE,
    top_k: int = DEFAULT_TOP_K,
    candidates: int = DEFAULT_CANDIDATES,
    doc_type: str | None = None,
    reranker: Reranker | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> RetrievalResult:
    """Scenario-scoped retrieval. ``embedder`` is only asked to embed the query in dense/hybrid mode
    (BM25 needs just its ``model_name`` and ``dim`` for the index checks)."""
    validate_settings(mode, top_k, candidates, rrf_k)
    if not query.strip():
        raise ValueError("query is empty")
    started = time.perf_counter()
    timings: dict[str, float] = {}
    notes: list[str] = []
    dense: list[SearchHit] = []
    lexical: list[SearchHit] = []
    if mode != "bm25":
        t = time.perf_counter()
        dense = search_documents(client, embedder, scenario, query, candidates, doc_type, chunking, collection)
        timings["dense"] = _ms(t)
    if mode != "dense":
        t = time.perf_counter()
        chunks = load_chunks(client, embedder, scenario, chunking, collection)
        try:
            lexical = bm25_search(chunks, query, candidates, doc_type)
        except NoSearchableTermsError:
            if mode == "bm25":
                raise  # BM25 alone cannot answer such a query; say so instead of returning nothing
            notes.append(
                "BM25 skipped: the query has no searchable terms (only stop words or punctuation); "
                "the hybrid result uses the dense ranking alone."
            )
        timings["bm25"] = _ms(t)

    by_id = {h.chunk_id: h for h in lexical} | {h.chunk_id: h for h in dense}
    dense_pos = {h.chunk_id: (r, h.score) for r, h in enumerate(dense, 1)}
    bm25_pos = {h.chunk_id: (r, h.score) for r, h in enumerate(lexical, 1)}
    fused = rrf_scores([list(dense_pos), list(bm25_pos)], rrf_k) if mode == "hybrid" else {}
    if mode == "hybrid":

        def best_rank(cid: str) -> int:
            return min(pos[cid][0] for pos in (dense_pos, bm25_pos) if cid in pos)

        order = sorted(fused, key=lambda c: (-fused[c], best_rank(c), by_id[c].doc_id, by_id[c].chunk_index))
        order = order[:candidates]
        primary = fused
    else:
        source = dense_pos if mode == "dense" else bm25_pos
        order = list(source)
        primary = {c: s for c, (_, s) in source.items()}
    timings["retrieval"] = _ms(started)

    rerank: dict[str, float] = {}
    if reranker is not None and order:
        t = time.perf_counter()
        with telemetry.span(
            "rerank",
            ledgerwizard__reranker=getattr(reranker, "model_name", None),
            ledgerwizard__rerank__candidates=len(order),
        ):
            rerank = dict(zip(order, reranker.score(query, [by_id[c].text for c in order]), strict=True))
        order = sorted(order, key=lambda c: -rerank[c])  # stable: ties keep the retrieval order
        timings["rerank"] = _ms(t)
    timings["total"] = _ms(started)

    hits = [
        RankedHit(
            hit=by_id[c],
            rank=rank,
            score=rerank[c] if rerank else primary[c],
            dense_rank=dense_pos[c][0] if c in dense_pos else None,
            dense_score=dense_pos[c][1] if c in dense_pos else None,
            bm25_rank=bm25_pos[c][0] if c in bm25_pos else None,
            bm25_score=bm25_pos[c][1] if c in bm25_pos else None,
            rrf_score=fused.get(c),
            rerank_score=rerank.get(c),
        )
        for rank, c in enumerate(order[:top_k], 1)
    ]
    return RetrievalResult(
        mode=mode, reranked=reranker is not None, hits=hits, candidates=len(order), timings_ms=timings, notes=notes
    )
