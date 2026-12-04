"""Test support for the Streamlit presentation layer (``app.py`` and ``ledger_wizard.ui``): a fake ``st`` and one
patch helper. Unit tests replace Streamlit and the app's services at this boundary."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import make_context, make_documents

import app
from ledger_wizard.rag.citations import CitationCheck
from ledger_wizard.rag.context import build_context
from ledger_wizard.rag.generation import Citation, RagAnswer
from ledger_wizard.rag.pipeline import GenerationInfo, RagResult
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import IndexStatus, SearchHit
from ledger_wizard.ui import accounting, answers, common, conversation, evaluation, multi_agent, rag, search

UI_MODULES = (app, common, accounting, search, answers, conversation, multi_agent, rag, evaluation)


def fake_streamlit() -> MagicMock:
    fake = MagicMock(name="st")
    fake.columns.side_effect = lambda spec: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    fake.tabs.side_effect = lambda labels: [MagicMock(name=f"tab{i}") for i, _ in enumerate(labels)]
    fake.session_state = {}
    return fake


def texts(mock_method) -> str:
    return " ".join(str(c.args[0]) for c in mock_method.call_args_list if c.args)


def patch_ui(monkeypatch, **names) -> None:
    """Replace each name in every UI module that uses it (the modules import Streamlit and their services by name)."""
    for name, value in names.items():
        found = [m for m in UI_MODULES if hasattr(m, name)]
        assert found, f"no UI module uses {name!r}"
        for module in found:
            monkeypatch.setattr(module, name, value)


MOCK_LABEL, LIVE_LABEL = list(rag.GENERATION_LABELS)


STANDARD, AGENTIC, LANGGRAPH, MULTI_AGENT = list(rag.PIPELINE_LABELS)


AGENTIC_MOCK, AGENTIC_LIVE = list(rag.AGENTIC_GENERATION_LABELS)


LOCAL_BACKEND, MCP_BACKEND = list(rag.BACKEND_LABELS)


STATELESS, STATEFUL = list(rag.MEMORY_LABELS)


APP_SCENARIO = SimpleNamespace(
    name="unit", title="T", description="", context=make_context(), documents=make_documents()
)


def app_ranked(doc_index, rank, start=0, end=None, **kw):
    d = APP_SCENARIO.documents[doc_index]
    end = len(d.text) if end is None else end
    return RankedHit(
        SearchHit(0.5, "unit", d.doc_id, d.doc_type, kw.pop("chunk", 0), start, end, d.text[start:end], 9),
        rank=rank,
        score=kw.pop("score", 0.03),
        **kw,
    )


def make_result(
    outcome="answered",
    decided_by="model",
    gen="mock",
    problems=(),
    error="",
    hits=None,
    budget=3000,
    checks=None,
    answer_text="EUR 1,000.00",
):
    hits = (
        hits
        if hits is not None
        else [
            app_ranked(0, 1, dense_rank=1, bm25_rank=2, rerank_score=2.5),
            app_ranked(2, 2, dense_rank=2, bm25_rank=None, rerank_score=-1.0),
        ]
    )
    retrieval = RetrievalResult("hybrid", True, hits, len(hits), {"retrieval": 12.0, "total": 12.0})
    pack = build_context(hits, APP_SCENARIO, budget)
    status = outcome if outcome in ("answered", "insufficient_evidence", "conflicting_evidence") else "answered"
    cid = pack.sources[0].chunk_id if pack.sources else "x"
    answer = (
        None
        if outcome.endswith("failed")
        else RagAnswer(
            status=status, answer=answer_text, citations=[Citation(chunk_id=cid, quote="Total due: EUR 1,000.00")]
        )
    )
    if checks is None:
        checks = (
            [
                CitationCheck(
                    cid, "Total due: EUR 1,000.00", not problems, problems[0] if problems else "", "D001", 120, 143
                )
            ]
            if answer
            else []
        )
    info = (
        None
        if decided_by == "pipeline" or gen is None
        else GenerationInfo(
            gen,
            "extractive-mock" if gen == "mock" else "claude-haiku-5-5",
            *((0, 0, 0.0) if gen == "mock" else (1500, 90, 0.000195)),
            210.0,
            "tool_use",
        )
    )
    return RagResult(
        question="What is due?",
        scenario="unit",
        mode="hybrid",
        reranked=True,
        outcome=outcome,
        decided_by=decided_by,
        answer=answer,
        citations=checks,
        citation_problems=list(problems),
        retrieval=None if outcome == "retrieval_failed" else retrieval,
        context=None if outcome == "retrieval_failed" else pack,
        generation=info,
        prompt_estimated_tokens=1234,
        error=error,
        timings_ms={"retrieval": 12.0, "generation": 210.0, "total": 225.0},
    )


@pytest.fixture
def ui(monkeypatch):
    st = fake_streamlit()
    col = MagicMock(name="column")
    st.columns.side_effect = lambda spec: [col] * spec
    env = SimpleNamespace(
        st=st,
        col=col,
        client=MagicMock(name="qdrant"),
        status=IndexStatus("indexed", 3),
        asked=[],
        result=make_result(),
        clicks=False,
        method="Hybrid",
        generation=MOCK_LABEL,
        pipeline=STANDARD,
        asked_agentic=[],
        answer_with={},
        backend=LOCAL_BACKEND,
        memory=STATELESS,
        boxes={"Rerank": True, "I": False},
        question="What is due?",
        numbers={"Final top-k": 5, "Candidate depth": 20, "Context budget (estimated tokens)": 3000},
        model_cached=True,
        reranker_cached=True,
        load_error=None,
    )
    st.text_input.side_effect = lambda label, **kw: env.question
    st.radio.side_effect = lambda label, options, **kw: {
        "Retrieval method": env.method,
        "Pipeline": env.pipeline,
        "Retrieval backend": env.backend,
        "Memory": env.memory,
    }.get(label, env.generation)
    st.checkbox.side_effect = lambda label, **kw: env.boxes[label.split()[0]]
    st.button.side_effect = lambda label, **kw: env.clicks
    col.number_input.side_effect = lambda label, **kw: env.numbers[label]

    def status(c, e, sc, ch):
        if isinstance(env.status, Exception):
            raise env.status
        return env.status

    def fake_answer(pipeline, retrieval, scenario, question, **kw):
        """Records each run with its retrieval settings spelled out; standard runs in ``asked``, the others in
        ``asked_agentic``, unless the test installed its own stand-in for that pipeline in ``answer_with``."""
        s = retrieval.settings
        kw |= {"mode": s.mode, "top_k": s.top_k, "candidates": s.candidates, "reranker": retrieval.reranker}
        kw["context_budget"] = kw["agent"].context_budget
        if pipeline in env.answer_with:
            return env.answer_with[pipeline](kw)
        (env.asked if pipeline == "standard" else env.asked_agentic).append(
            (retrieval.embedder, scenario.name, question, kw)
        )
        return env.result

    def load_embedder():
        if env.load_error:
            raise env.load_error
        return "EMBEDDER"

    patch_ui(monkeypatch, st=st)
    patch_ui(monkeypatch, get_qdrant=lambda: env.client)
    patch_ui(monkeypatch, get_embedder=load_embedder)
    patch_ui(monkeypatch, get_reranker=lambda: "RERANKER")
    patch_ui(monkeypatch, is_model_cached=lambda: env.model_cached)
    patch_ui(monkeypatch, is_reranker_cached=lambda: env.reranker_cached)
    patch_ui(monkeypatch, index_status=status)

    patch_ui(monkeypatch, answer=fake_answer)
    return env
