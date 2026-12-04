"""The typed contract shared by the LedgerWizard MCP server and client.

The server derives its tool output schema from ``SearchResult`` (the MCP SDK publishes it as ``output_schema``), and
the client validates every structured result against the same model, so both sides agree on one definition.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TOOL_NAME = "search_documents"
SCENARIO_URI = "ledgerwizard://scenario"
READINESS_URI = "ledgerwizard://retrieval/readiness"
MAX_QUERY_CHARS = 500  # the same bound as the agent's search_documents arguments
# The exact text of the one *recoverable* tool error: a query without searchable lexical terms (BM25 only). The server
# raises it verbatim; the client accepts only this exact message (with the SDK's tool-error prefix) as that case.
# Every other tool error, including any that merely mentions similar words, is an infrastructure failure.
NO_SEARCHABLE_TERMS = "[ledgerwizard:no-searchable-terms] the query has no searchable terms"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)  # no unknown fields, no NaN or infinite numbers


class RetrievalConfig(_Strict):
    """Fixed at server startup by the trusted host; never taken from a tool call."""

    mode: Literal["dense", "bm25", "hybrid"]
    top_k: int = Field(ge=1)
    candidates: int = Field(ge=1, le=50)  # store.MAX_TOP_K
    rrf_k: int = Field(ge=1)
    reranker: str | None = Field(description="cross-encoder model name, or null when reranking is off")
    embedding: str = Field(min_length=1)
    index: Literal["memory", "qdrant"] = Field(description="'memory' (built at startup) or 'qdrant' (local server)")

    @model_validator(mode="after")
    def _top_k_within_candidates(self) -> RetrievalConfig:
        if self.top_k > self.candidates:
            raise ValueError("top_k must not exceed candidates")
        return self


class Chunk(_Strict):
    scenario_id: str
    doc_id: str
    doc_type: str | None
    chunk_index: int = Field(ge=0)
    chunk_id: str
    char_start: int = Field(ge=0, description="offset of the chunk in the original document text")
    char_end: int = Field(ge=1)
    text: str = Field(description="the chunk's original text, unmodified")
    token_count: int = Field(ge=1)
    retriever_score: float = Field(description="score from the retriever that found it (cosine or BM25)")


class Hit(_Strict):
    chunk: Chunk
    rank: int = Field(ge=1, description="final 1-based rank")
    score: float = Field(description="the score that decided the final order")
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class SearchResult(_Strict):
    """Ranked chunks of the configured scenario. No agent state: the host decides what to show the model."""

    scenario: str
    query: str
    doc_type: str | None
    config: RetrievalConfig
    reranked: bool
    candidates: int = Field(ge=0, description="size of the candidate set that was fused or reranked")
    hits: list[Hit]
    notes: list[str] = Field(description="diagnostics, e.g. a retriever that had nothing to match")
    timings_ms: dict[str, float]


def schema_structure(schema: Any) -> Any:
    """A JSON schema without titles and descriptions: the types, constraints, required fields and nesting that
    matter for compatibility, independent of wording."""
    if isinstance(schema, dict):
        return {k: schema_structure(v) for k, v in schema.items() if k not in ("title", "description")}
    if isinstance(schema, list):
        return [schema_structure(v) for v in schema]
    return schema


# The input contract the host relies on: exactly query (1-500 chars, required) and an optional, nullable doc_type.
EXPECTED_INPUT_STRUCTURE = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS},
        "doc_type": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
    },
    "required": ["query"],
}


class DocumentInfo(_Strict):
    doc_id: str
    doc_type: str | None
    filename: str


class ScenarioInfo(_Strict):
    scenario: str
    title: str
    doc_types: list[str]
    documents: list[DocumentInfo]
    config: RetrievalConfig


class Readiness(_Strict):
    ready: bool
    scenario: str
    detail: str = Field(description="why retrieval cannot run, or 'ready'")
