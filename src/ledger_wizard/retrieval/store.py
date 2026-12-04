"""Qdrant vector store: collection validation, idempotent scenario indexing, scenario-scoped search.

Point identity = uuid5(scenario_id / doc_id / chunk_index), so document IDs that repeat
across scenarios never collide and re-indexing overwrites instead of duplicating.
Every point carries ``index_config`` (model, dimensions, chunking); a collection built with
another configuration is rejected rather than silently mixed.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig, chunk_text
from ledger_wizard.retrieval.embedding import Embedder

COLLECTION = "ledgerwizard_documents"
MAX_TOP_K = 50
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/ledger-wizard/chunks")
# Payload is an explicit whitelist: only safe document data, never roles, gold answers or mock responses.
PAYLOAD_FIELDS = (
    "scenario_id",
    "doc_id",
    "doc_type",
    "title",
    "source",
    "chunk_index",
    "chunk_count",
    "char_start",
    "char_end",
    "token_count",
    "text",
    "doc_sha256",
    "index_config",
)


class IncompatibleIndexError(RuntimeError):
    """The existing collection was built with different vectors or chunking."""


class StaleIndexError(RuntimeError):
    """Indexed content no longer matches the scenario's current documents."""


@dataclass(frozen=True)
class IndexReport:
    scenario_id: str
    documents: int
    chunks: int
    skipped_empty: list[str]
    points_before: int
    points_after: int
    seconds: float


@dataclass(frozen=True)
class SearchHit:
    score: float
    scenario_id: str
    doc_id: str
    doc_type: str | None
    chunk_index: int
    char_start: int
    char_end: int
    text: str
    token_count: int

    @property
    def chunk_id(self) -> str:
        """The chunk's identity (= its Qdrant point id); shared by dense and BM25 results."""
        return chunk_id(self.scenario_id, self.doc_id, self.chunk_index)


@dataclass(frozen=True)
class IndexStatus:
    state: Literal["no_collection", "incompatible", "not_indexed", "stale", "indexed"]
    chunks: int
    detail: str = ""


def index_config_id(embedder: Embedder, chunking: ChunkingConfig) -> str:
    return f"{embedder.model_name},dim={embedder.dim},{chunking.config_id}"


def chunk_id(scenario_id: str, doc_id: str, index: int) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, f"{scenario_id}/{doc_id}/{index}"))


def _match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def scenario_filter(scenario_id: str, doc_type: str | None = None) -> models.Filter:
    """The mandatory scenario scope (plus an optional document-type condition)."""
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario_id is required")
    must = [_match("scenario_id", scenario_id)]
    if doc_type:
        must.append(_match("doc_type", doc_type))
    return models.Filter(must=must)


def ensure_collection(
    client: QdrantClient,
    embedder: Embedder,
    chunking: ChunkingConfig,
    collection: str = COLLECTION,
    payload_index: bool = True,
) -> None:
    """Create the collection if missing; otherwise verify it matches. Never deletes anything.

    ``payload_index`` adds a keyword index on scenario_id (server mode; Qdrant local mode ignores indexes).
    """
    if client.collection_exists(collection):
        problem = _incompatibility(client, collection, embedder, chunking)
        if problem:
            raise IncompatibleIndexError(problem)
    else:
        client.create_collection(
            collection, vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE)
        )
    if payload_index:
        client.create_payload_index(collection, "scenario_id", models.PayloadSchemaType.KEYWORD)


def _incompatibility(client: QdrantClient, collection: str, embedder: Embedder, chunking: ChunkingConfig) -> str:
    """Why an existing collection cannot be used with this model/chunking ('' if it can)."""
    config_id = index_config_id(embedder, chunking)
    vectors = client.get_collection(collection).config.params.vectors
    if (
        not isinstance(vectors, models.VectorParams)
        or vectors.size != embedder.dim
        or vectors.distance != models.Distance.COSINE
    ):
        return f"collection {collection!r} has incompatible vectors; expected {embedder.dim}-dim cosine"
    clash, _ = client.scroll(
        collection,
        limit=1,
        with_payload=["index_config"],
        scroll_filter=models.Filter(must_not=[_match("index_config", config_id)]),
    )
    if clash:
        return (
            f"collection {collection!r} contains points built with "
            f"{clash[0].payload.get('index_config')!r}, not {config_id!r}"
        )
    return ""


def index_status(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> IndexStatus:
    """Read-only status for one scenario; never creates or changes anything.

    Compares the indexed ``doc_sha256`` values with the scenario's current documents, so changed,
    added, removed or now-empty documents make the index ``stale``. ``embedder`` only needs
    ``model_name`` and ``dim`` (the ``BgeEmbedder`` class works without loading the model).
    """
    if not client.collection_exists(collection):
        return IndexStatus("no_collection", 0, f"collection {collection!r} does not exist yet")
    problem = _incompatibility(client, collection, embedder, chunking)
    if problem:
        return IndexStatus("incompatible", 0, problem)
    indexed, chunks = _indexed_hashes(client, collection, scenario.name)
    if not chunks:
        return IndexStatus("not_indexed", 0)
    changes = _freshness_problems(scenario, indexed)
    if changes:
        return IndexStatus("stale", chunks, "; ".join(changes))
    return IndexStatus("indexed", chunks)


def doc_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _current_hashes(scenario: Scenario) -> dict[str, str]:
    """doc_id -> hash for documents that produce chunks (whitespace-only documents are not indexed)."""
    return {d.doc_id: doc_sha256(d.text) for d in scenario.documents if d.text.strip()}


def _indexed_hashes(client: QdrantClient, collection: str, scenario_id: str) -> tuple[dict[str, set[str]], int]:
    """doc_id -> doc_sha256 values stored for this scenario, and the number of its points."""
    hashes: dict[str, set[str]] = {}
    count, offset = 0, None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=scenario_filter(scenario_id),
            limit=256,
            offset=offset,
            with_payload=["doc_id", "doc_sha256"],
            with_vectors=False,
        )
        for p in points:
            count += 1
            hashes.setdefault(p.payload.get("doc_id"), set()).add(p.payload.get("doc_sha256"))
        if offset is None:
            return hashes, count


def _freshness_problems(scenario: Scenario, indexed: dict[str, set[str]]) -> list[str]:
    current = _current_hashes(scenario)
    groups = {
        "changed": [d for d in current if d in indexed and indexed[d] != {current[d]}],
        "added": [d for d in current if d not in indexed],
        "removed or empty": [d for d in indexed if d not in current],
    }
    return [f"{label}: {', '.join(sorted(ids))}" for label, ids in groups.items() if ids]


def _count(client: QdrantClient, collection: str, scenario_id: str) -> int:
    return client.count(collection, count_filter=scenario_filter(scenario_id), exact=True).count


def index_scenario(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
    payload_index: bool = True,
) -> IndexReport:
    """(Re)index one scenario. All chunks are embedded before anything is written or deleted;
    afterwards stale chunks and removed/empty documents of this scenario are deleted."""
    started = time.perf_counter()
    ensure_collection(client, embedder, chunking, collection, payload_index)
    config_id = index_config_id(embedder, chunking)
    sid = scenario.name

    points: dict[str, list[models.PointStruct]] = {}
    skipped = []
    for doc in scenario.documents:
        chunks = chunk_text(doc.text, embedder, chunking)
        if not chunks:
            skipped.append(doc.doc_id)
            continue
        vectors = embedder.embed_passages([c.text for c in chunks])
        digest = doc_sha256(doc.text)
        points[doc.doc_id] = [
            models.PointStruct(
                id=chunk_id(sid, doc.doc_id, c.index),
                vector=vec,
                payload={
                    "scenario_id": sid,
                    "doc_id": doc.doc_id,
                    "doc_type": doc.doc_type,
                    "title": doc.title,
                    "source": doc.filename,
                    "chunk_index": c.index,
                    "chunk_count": len(chunks),
                    "char_start": c.start,
                    "char_end": c.end,
                    "token_count": c.token_count,
                    "text": c.text,
                    "doc_sha256": digest,
                    "index_config": config_id,
                },
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]

    before = _count(client, collection, sid)
    for doc_id, doc_points in points.items():
        client.upsert(collection, points=doc_points, wait=True)
        stale = scenario_filter(sid)
        stale.must.append(_match("doc_id", doc_id))
        stale.must_not = [models.HasIdCondition(has_id=[p.id for p in doc_points])]
        client.delete(collection, points_selector=models.FilterSelector(filter=stale), wait=True)
    gone = scenario_filter(sid)
    gone.must_not = [models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(points)))] if points else []
    client.delete(collection, points_selector=models.FilterSelector(filter=gone), wait=True)

    return IndexReport(
        scenario_id=sid,
        documents=len(points),
        chunks=sum(len(p) for p in points.values()),
        skipped_empty=skipped,
        points_before=before,
        points_after=_count(client, collection, sid),
        seconds=time.perf_counter() - started,
    )


def require_current_index(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> dict[str, str]:
    """Raise unless the scenario's index is compatible and fresh; returns the current doc_id -> hash map.

    Shared by every retrieval mode (dense search and the BM25 chunk loader).
    """
    status = index_status(client, embedder, scenario, chunking, collection)
    if status.state == "incompatible":
        raise IncompatibleIndexError(status.detail)
    if status.state in ("no_collection", "not_indexed"):
        raise LookupError(f"scenario {scenario.name!r} is not indexed ({status.detail or 'no chunks'}); index it first")
    if status.state == "stale":
        raise StaleIndexError(f"index for {scenario.name!r} is out of date ({status.detail}); reindex it")
    return _current_hashes(scenario)


def _hit(payload: dict, score: float, scenario_id: str, current: dict[str, str]) -> SearchHit:
    """A checked result: from this scenario and from the current version of its document."""
    if payload.get("scenario_id") != scenario_id:
        raise RuntimeError(f"scenario isolation violated: got a point from {payload.get('scenario_id')!r}")
    if payload.get("doc_sha256") != current.get(payload.get("doc_id")):
        raise StaleIndexError(f"{payload.get('doc_id')} changed since indexing; reindex {scenario_id!r}")
    return SearchHit(
        score=score,
        scenario_id=scenario_id,
        doc_id=payload["doc_id"],
        doc_type=payload.get("doc_type"),
        chunk_index=payload["chunk_index"],
        char_start=payload["char_start"],
        char_end=payload["char_end"],
        text=payload["text"],
        token_count=payload["token_count"],
    )


def search_documents(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    query: str,
    top_k: int = 5,
    doc_type: str | None = None,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> list[SearchHit]:
    """Semantic search restricted to one scenario. Enforced here, for every caller:

    * scenario scope (filter + per-result check),
    * compatibility (vector size, cosine distance, model and chunking stamp),
    * freshness (index built from the scenario's current documents; each hit's hash re-checked),
    so returned text and offsets always refer to the current document version.
    """
    scope = scenario_filter(scenario.name, doc_type)
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
    current = require_current_index(client, embedder, scenario, chunking, collection)
    vector = embedder.embed_query(query)
    result = client.query_points(collection, query=vector, query_filter=scope, limit=top_k, with_payload=True)
    return [_hit(p.payload or {}, p.score, scenario.name, current) for p in result.points]


def load_chunks(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
) -> list[SearchHit]:
    """All indexed chunks of one scenario (``score`` 0.0), with the same scope, compatibility and
    freshness checks as ``search_documents``. BM25 ranks these, so lexical and dense results share
    chunk identities, text and offsets. ``embedder`` only needs ``model_name`` and ``dim``."""
    current = require_current_index(client, embedder, scenario, chunking, collection)
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=scenario_filter(scenario.name),
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        chunks += [_hit(p.payload or {}, 0.0, scenario.name, current) for p in points]
        if offset is None:
            return sorted(chunks, key=lambda c: (c.doc_id, c.chunk_index))
