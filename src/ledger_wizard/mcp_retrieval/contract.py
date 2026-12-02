"""The typed contract shared by the LedgerWizard MCP server and client.

The server derives its tool output schema from ``SearchResult`` (the MCP SDK publishes it as ``output_schema``), and
the client validates every structured result against the same model, so both sides agree on one definition.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

TOOL_NAME = "search_documents"
SCENARIO_URI = "ledgerwizard://scenario"
READINESS_URI = "ledgerwizard://retrieval/readiness"
MAX_QUERY_CHARS = 500  # the same bound as the agent's search_documents arguments


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrievalConfig(_Strict):
    """Fixed at server startup by the trusted host; never taken from a tool call."""

    mode: str
    top_k: int
    candidates: int
    rrf_k: int
    reranker: str | None = Field(description="cross-encoder model name, or null when reranking is off")
    embedding: str
    index: str = Field(description="'memory' (built at startup) or 'qdrant' (the local server's collection)")


class Chunk(_Strict):
    scenario_id: str
    doc_id: str
    doc_type: str | None
    chunk_index: int
    chunk_id: str
    char_start: int = Field(description="offset of the chunk in the original document text")
    char_end: int
    text: str = Field(description="the chunk's original text, unmodified")
    token_count: int
    retriever_score: float = Field(description="score from the retriever that found it (cosine or BM25)")


class Hit(_Strict):
    chunk: Chunk
    rank: int = Field(description="final 1-based rank")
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
    candidates: int = Field(description="size of the candidate set that was fused or reranked")
    hits: list[Hit]
    notes: list[str] = Field(description="diagnostics, e.g. a retriever that had nothing to match")
    timings_ms: dict[str, float]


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
