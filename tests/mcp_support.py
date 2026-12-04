"""Test doubles for the MCP retrieval backend: an in-memory server over stubbed retrieval (``env``) and the stdio
test launcher (``params``, ``expected``)."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FakeEmbedder, make_documents
from mcp import StdioServerParameters

from ledger_wizard.mcp_retrieval import server
from ledger_wizard.mcp_retrieval.contract import RetrievalConfig
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit

DOCS = make_documents()


SC = SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS)


CONFIG = RetrievalConfig(
    mode="hybrid", top_k=3, candidates=10, rrf_k=60, reranker=None, embedding="fake", index="memory"
)


def hit(i, rank, scenario="unit", text=None):
    d = DOCS[i]
    return RankedHit(
        SearchHit(0.5, scenario, d.doc_id, d.doc_type, 0, 0, len(d.text), d.text if text is None else text, 9),
        rank=rank,
        score=1.0 / rank,
        dense_rank=rank,
        dense_score=0.5,
        rrf_score=0.03,
    )


@pytest.fixture
def env(monkeypatch):
    env = SimpleNamespace(calls=[], hits=[hit(0, 1), hit(2, 2)], error=None, not_ready=None)

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        env.calls.append(SimpleNamespace(scenario=scenario.name, query=query, doc_type=doc_type, top_k=top_k))
        if env.error:
            raise env.error
        hits = [h for h in env.hits if doc_type is None or h.hit.doc_type == doc_type]
        return RetrievalResult(mode, False, hits, len(hits), {"retrieval": 1.0}, ["a note"])

    def fake_preflight(*args):
        if env.not_ready:
            raise env.not_ready

    monkeypatch.setattr(server, "retrieve", fake_retrieve)
    monkeypatch.setattr(server, "preflight", fake_preflight)
    env.server = server.build_server(server.Services(SC, CONFIG, "qdrant", SimpleNamespace(model_name="fake"), None))
    return env


HELPER = Path(__file__).parent / "mcp_stdio_server.py"


def params(scenario="a_normal", *flags, top_k=5):
    return StdioServerParameters(
        command=sys.executable,
        args=[str(HELPER), "--scenario", scenario, "--top-k", str(top_k), *flags],
        env={"PYTHONIOENCODING": "utf-8"},
    )


def expected(top_k=5):
    """What the host expects from the test launcher (fake embeddings, no reranker, in-memory index)."""
    return RetrievalConfig(
        mode="hybrid",
        top_k=top_k,
        candidates=10,
        rrf_k=60,
        reranker=None,
        embedding=FakeEmbedder(dim=1024).model_name,
        index="memory",
    )


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
