"""JSON-compatible graph state: explicit conversions between the project's records and plain data.

LangGraph checkpoints the graph state. With the restricted serializer (no pickle, no arbitrary classes) only
JSON-like values and LangChain messages survive a round trip, so the LangGraph Agentic RAG state keeps search
records, evidence sources, ranked hits and the answer as plain dicts, and the nodes convert them to the typed
objects the shared logic uses (``agentic.execute_search``, ``finalize``) at their boundaries. Repeated-query keys,
which are ``(query, doc_type)`` tuples in the native loop, are stored as JSON strings.

``result_to_json`` / ``result_from_json`` convert a whole agentic result, so the stateful mode can persist a turn's
candidate (answer, citation checks, evidence, searches, usage, cost, timings, events, backend calls) and restore it
exactly after a restart, without recomputing anything.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from ledger_wizard.rag.agentic import AgenticResult, SearchRecord
from ledger_wizard.rag.citations import CitationCheck
from ledger_wizard.rag.context import ContextPack, ContextSource, SkippedChunk
from ledger_wizard.rag.generation import RagAnswer
from ledger_wizard.rag.pipeline import GenerationInfo
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit


def source_to_json(s: ContextSource) -> dict[str, Any]:
    return dataclasses.asdict(s) | {"overlaps": list(s.overlaps)}


def source_from_json(d: dict[str, Any]) -> ContextSource:
    return ContextSource(**(d | {"overlaps": tuple(d["overlaps"])}))


def hit_to_json(h: RankedHit) -> dict[str, Any]:
    return dataclasses.asdict(h)


def hit_from_json(d: dict[str, Any]) -> RankedHit:
    return RankedHit(SearchHit(**d["hit"]), **{k: v for k, v in d.items() if k != "hit"})


def retrieval_to_json(r: RetrievalResult | None) -> dict[str, Any] | None:
    if r is None:
        return None
    return {
        "mode": r.mode,
        "reranked": r.reranked,
        "hits": [hit_to_json(h) for h in r.hits],
        "candidates": r.candidates,
        "timings_ms": dict(r.timings_ms),
        "notes": list(r.notes),
    }


def retrieval_from_json(d: dict[str, Any] | None) -> RetrievalResult | None:
    if d is None:
        return None
    return RetrievalResult(
        d["mode"], d["reranked"], [hit_from_json(h) for h in d["hits"]], d["candidates"], d["timings_ms"], d["notes"]
    )


def search_to_json(s: SearchRecord) -> dict[str, Any]:
    return {f.name: getattr(s, f.name) for f in dataclasses.fields(s) if f.name != "retrieval"} | {
        "retrieval": retrieval_to_json(s.retrieval)
    }


def search_from_json(d: dict[str, Any]) -> SearchRecord:
    return SearchRecord(
        **(
            d
            | {
                "retrieval": retrieval_from_json(d["retrieval"]),
                "delivered": list(d["delivered"]),
                "already_provided": list(d["already_provided"]),
                "omitted_for_budget": list(d["omitted_for_budget"]),
                "undelivered": list(d["undelivered"]),
            }
        )
    )


def seen_to_json(seen: dict[tuple[str, str | None], int]) -> dict[str, int]:
    return {json.dumps(list(key)): number for key, number in seen.items()}


def seen_from_json(seen: dict[str, int]) -> dict[tuple[str, str | None], int]:
    return {tuple(json.loads(key)): number for key, number in seen.items()}  # type: ignore[misc]


def result_to_json(result: AgenticResult) -> dict[str, Any]:
    """Every field of an agentic result (or a subclass) as plain JSON."""
    return json.loads(json.dumps(dataclasses.asdict(result), default=lambda o: o.model_dump(mode="json")))


def result_from_json(d: dict[str, Any], cls: type[AgenticResult] = AgenticResult) -> AgenticResult:
    """The typed result ``result_to_json`` produced, field for field."""
    ctx, gen = d["context"], d["generation"]
    return cls(
        **(
            d
            | {
                "answer": RagAnswer.model_validate(d["answer"]) if d["answer"] else None,
                "citations": [CitationCheck(**c) for c in d["citations"]],
                "retrieval": retrieval_from_json(d["retrieval"]),
                "context": None
                if ctx is None
                else ContextPack(
                    [source_from_json(s) for s in ctx["sources"]],
                    [SkippedChunk(**s) for s in ctx["skipped"]],
                    ctx["budget"],
                    ctx["estimated_tokens"],
                ),
                "generation": None if gen is None else GenerationInfo(**gen),
                "searches": [search_from_json(s) for s in d["searches"]],
                "undelivered": [source_from_json(s) for s in d["undelivered"]],
            }
        )
    )
