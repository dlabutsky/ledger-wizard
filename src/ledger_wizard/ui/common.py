"""Shared presentation helpers of the Streamlit app: number formatting, the one-use live-run confirmation, the cached models and Qdrant client, and the retrieval a run uses. Decides nothing about results."""

from __future__ import annotations

import os
from decimal import Decimal

import streamlit as st

from ledger_wizard.ingestion import Scenario
from ledger_wizard.mcp_retrieval.client import McpRetrieval, expected_config, server_parameters
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.cli import DEFAULT_QDRANT_URL, connect
from ledger_wizard.retrieval.embedding import BgeEmbedder
from ledger_wizard.retrieval.rerank import RERANK_MODEL, CrossEncoderReranker
from ledger_wizard.retrieval.search import Mode, Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_status


def fmt(x: Decimal | None) -> str:
    return "—" if x is None else f"{x:,.2f}"


def num(x: float | None, digits: int) -> float | None:
    """Rounded number, or None (an empty cell) so the column stays numeric for Streamlit's Arrow tables."""
    return None if x is None else round(x, digits)


MODE_LABELS: dict[str, Mode] = {"Dense": "dense", "BM25": "bm25", "Hybrid": "hybrid"}

CONSENT_NONCE = "consent_nonce"


def consent_key(base: str) -> str:
    """Widget key of a one-use live-call confirmation (changes after each authorized run)."""
    return f"{base}_{st.session_state.get(CONSENT_NONCE, 0)}"


def spend_consent() -> None:
    st.session_state[CONSENT_NONCE] = st.session_state.get(CONSENT_NONCE, 0) + 1


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder() -> BgeEmbedder:
    """One model instance for all reruns and sessions; loaded on first explicit use only."""
    return BgeEmbedder()


@st.cache_resource(show_spinner="Loading reranking model…")
def get_reranker() -> CrossEncoderReranker:
    """Loaded on the first search that asks for reranking; never at startup."""
    return CrossEncoderReranker()


@st.cache_resource(show_spinner=False)
def get_qdrant():
    return connect()


def qdrant_url() -> str:
    return os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL)


def scenario_index_status(client, scenario: Scenario, chunking: ChunkingConfig):
    try:
        return index_status(client, BgeEmbedder, scenario, chunking)
    except Exception as exc:
        st.error(f"Could not read the index status: {type(exc).__name__}: {exc}")
        return None


AGENT = AgentConfig()  # app-side limits for Agentic RAG (the context budget comes from the input below)


def retrieval_models(backend: str, mode: str, rerank: bool) -> tuple:
    """(embedder, reranker) for this app process; with MCP nothing is loaded here (the server retrieves)."""
    if backend == "mcp":
        return None, (RERANK_MODEL if rerank else None)
    return (BgeEmbedder if mode == "bm25" else get_embedder()), (get_reranker() if rerank else None)


def retrieval_settings(params: dict, chunking: ChunkingConfig) -> RetrievalSettings:
    return RetrievalSettings(params["mode"], params["top_k"], params["candidates"], chunking=chunking)


def build_retrieval(client, backend: str, settings: RetrievalSettings, rerank: bool) -> Retrieval:
    """The run's retrieval: this app's client, the cached models (none with MCP) and the chosen settings."""
    embedder, reranker = retrieval_models(backend, settings.mode, rerank)
    return Retrieval(client, embedder, reranker, settings)


def mcp_backend(scenario: Scenario, settings: RetrievalSettings, rerank: bool) -> McpRetrieval:
    """A stdio MCP server for one run, serving exactly these settings over this app's Qdrant collection."""
    config = expected_config(
        mode=settings.mode, top_k=settings.top_k, candidates=settings.candidates, rerank=rerank, index="qdrant"
    )
    return McpRetrieval(server_parameters(scenario.name, config, qdrant_url()), scenario, config)
