"""Unit tests for the "Ask documents (RAG)" tab (streamlit, Qdrant, models and the RAG pipeline mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import make_context, make_documents
from test_unit_agentic import Model, answer, search
from test_unit_rag import LONG, message
from test_unit_rag import SCENARIO as RAG_SCENARIO
from test_unit_rag import ranked as rag_ranked
from ui_support import fake_streamlit, patch_ui, texts

import app
from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, langgraph_agentic
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.rag.citations import CitationCheck
from ledger_wizard.rag.context import build_context
from ledger_wizard.rag.generation import Citation, RagAnswer
from ledger_wizard.rag.pipeline import GenerationInfo, RagResult
from ledger_wizard.retrieval.search import RankedHit, Retrieval, RetrievalResult
from ledger_wizard.retrieval.store import IndexStatus, SearchHit
from ledger_wizard.ui import answers as answers_ui
from ledger_wizard.ui import common as common_ui
from ledger_wizard.ui import rag as rag_ui

pytestmark = pytest.mark.unit
MOCK_LABEL, LIVE_LABEL = list(rag_ui.GENERATION_LABELS)
STANDARD, AGENTIC, LANGGRAPH, MULTI_AGENT = list(rag_ui.PIPELINE_LABELS)
AGENTIC_MOCK, AGENTIC_LIVE = list(rag_ui.AGENTIC_GENERATION_LABELS)
LOCAL_BACKEND, MCP_BACKEND = list(rag_ui.BACKEND_LABELS)
STATELESS, STATEFUL = list(rag_ui.MEMORY_LABELS)
SCENARIO = SimpleNamespace(name="unit", title="T", description="", context=make_context(), documents=make_documents())


def ranked(doc_index, rank, start=0, end=None, **kw):
    d = SCENARIO.documents[doc_index]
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
            ranked(0, 1, dense_rank=1, bm25_rank=2, rerank_score=2.5),
            ranked(2, 2, dense_rank=2, bm25_rank=None, rerank_score=-1.0),
        ]
    )
    retrieval = RetrievalResult("hybrid", True, hits, len(hits), {"retrieval": 12.0, "total": 12.0})
    pack = build_context(hits, SCENARIO, budget)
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


SETTINGS = Settings(model="claude-haiku-5-5")


def render(ui, click=False, scenario=SCENARIO):
    ui.clicks = click
    app.render_rag(scenario, SETTINGS)
    ui.clicks = False


def ask_disabled(ui):
    return ui.st.button.call_args.kwargs["disabled"]


# ------------------------------------------------------------------- setup and guards


def test_unreachable_qdrant(ui, monkeypatch):
    patch_ui(monkeypatch, get_qdrant=MagicMock(side_effect=ConnectionError("refused")))
    render(ui)
    assert "Qdrant is not reachable" in texts(ui.st.error)
    ui.st.button.assert_not_called()


def test_status_error_is_reported(ui):
    ui.status = RuntimeError("scroll failed")
    render(ui)
    assert "Could not read the index status" in texts(ui.st.error)
    ui.st.button.assert_not_called()


@pytest.mark.parametrize("state", ["not_indexed", "stale", "no_collection"])
def test_unindexed_scenario_is_sent_to_the_semantic_search_tab(ui, state):
    ui.status = IndexStatus(state, 0)
    render(ui)
    assert "Index it in the 🔎 Semantic search tab first" in texts(ui.st.warning)
    ui.st.button.assert_not_called()


def test_defaults_are_hybrid_with_reranking_and_mock_generation_and_nothing_runs_on_render(ui):
    render(ui)
    retrieval_radio = next(c for c in ui.st.radio.call_args_list if c.args[0] == "Retrieval method")
    assert retrieval_radio.kwargs["index"] == 2 and retrieval_radio.args[1][2] == "Hybrid"
    rerank_box = ui.st.checkbox.call_args_list[0]
    assert rerank_box.args[0].startswith("Rerank") and rerank_box.kwargs["value"] is True
    defaults = {c.args[0]: c.kwargs["value"] for c in ui.col.number_input.call_args_list}
    assert defaults == {"Final top-k": 5, "Candidate depth": 20, "Context budget (estimated tokens)": 3000}
    assert [c.args[0] for c in ui.st.checkbox.call_args_list] == [rerank_box.args[0]]  # no live consent in mock
    assert not ask_disabled(ui) and ui.asked == []
    assert "never creates, changes or approves accounting entries" in texts(ui.st.caption)


def test_live_generation_needs_explicit_consent(ui):
    ui.generation = LIVE_LABEL
    render(ui)
    consent = ui.st.checkbox.call_args_list[-1].args[0]
    assert consent == (
        "I allow one live API call to `claude-haiku-5-5` (thinking disabled, effort low, max_tokens 2048) for this run"
    )
    assert ask_disabled(ui)
    ui.boxes["I"] = True
    render(ui)
    assert not ask_disabled(ui)


@pytest.mark.parametrize(
    "method, rerank, model, reranker, disabled",
    [
        ("Hybrid", True, False, True, True),
        ("Dense", False, False, True, True),
        ("BM25", False, False, False, False),
        ("BM25", True, True, False, True),
    ],
)
def test_missing_models_block_asking(ui, method, rerank, model, reranker, disabled):
    ui.method, ui.boxes["Rerank"], ui.model_cached, ui.reranker_cached = method, rerank, model, reranker
    render(ui)
    assert ask_disabled(ui) is disabled
    assert ("Allow its one-time download in the 🔎 Semantic search tab" in texts(ui.st.info)) is disabled


# ------------------------------------------------------------------------- asking


def test_ask_runs_the_pipeline_once_with_the_chosen_settings(ui):
    render(ui, click=True)
    ((embedder, scenario, question, kw),) = ui.asked
    assert (embedder, scenario, question) == ("EMBEDDER", "unit", "What is due?")
    assert {k: kw[k] for k in ("mode", "reranker", "top_k", "candidates", "context_budget", "generation")} == {
        "mode": "hybrid",
        "reranker": "RERANKER",
        "top_k": 5,
        "candidates": 20,
        "context_budget": 3000,
        "generation": "mock",
    }
    assert kw["settings"] is SETTINGS
    render(ui)  # a rerun shows the stored answer and sends nothing
    assert len(ui.asked) == 1
    assert texts(ui.st.success).count("ANSWERED") == 2


def test_bm25_without_reranking_loads_no_model(ui):
    ui.method, ui.boxes["Rerank"] = "BM25", False
    render(ui, click=True)
    embedder, _, _, kw = ui.asked[0]
    assert embedder is common_ui.BgeEmbedder and kw["reranker"] is None and kw["mode"] == "bm25"


@pytest.mark.parametrize("change", ["question", "method", "rerank", "top_k", "candidates", "budget", "generation"])
def test_changed_settings_hide_the_answer_until_asked_again(ui, change):
    render(ui, click=True)
    ui.st.success.reset_mock()
    if change == "question":
        ui.question = "Another question?"
    elif change == "method":
        ui.method = "Dense"
    elif change == "rerank":
        ui.boxes["Rerank"] = False
    elif change == "generation":
        ui.generation, ui.boxes["I"] = LIVE_LABEL, True
    else:
        label = {
            "top_k": "Final top-k",
            "candidates": "Candidate depth",
            "budget": "Context budget (estimated tokens)",
        }[change]
        ui.numbers[label] += 1
    render(ui)
    ui.st.success.assert_not_called()
    assert "press Ask to run again (nothing is sent automatically)" in texts(ui.st.caption) and len(ui.asked) == 1


def test_answers_are_never_shown_for_another_scenario(ui):
    render(ui, click=True)
    ui.st.success.reset_mock()
    render(ui, scenario=SimpleNamespace(name="other", documents=[]))
    ui.st.success.assert_not_called()


@pytest.mark.parametrize(
    "question, numbers, warning",
    [
        ("   ", {}, "Enter a question."),
        ("q", {"Final top-k": 6, "Candidate depth": 5}, "Candidate depth must be at least the final top-k."),
    ],
)
def test_invalid_requests_are_not_sent(ui, question, numbers, warning):
    ui.question = question
    ui.numbers |= numbers
    render(ui, click=True)
    assert warning in texts(ui.st.warning) and ui.asked == []


def test_model_loading_failure_is_reported(ui):
    ui.load_error = OSError("download refused")
    render(ui, click=True)
    assert "Could not load a model: OSError: download refused" in texts(ui.st.error) and ui.asked == []


# ----------------------------------------------------------------------- rendering


def show(ui, result):
    ui.result = result
    render(ui, click=True)


def test_verified_mock_answer_shows_answer_citations_context_and_costs(ui):
    show(ui, make_result())
    assert "**ANSWERED** · all submitted citations structurally verified" in texts(ui.st.success)
    assert "> EUR 1,000.00" in texts(ui.st.markdown) and "**Question:** What is due?" in texts(ui.st.markdown)
    assert "not a language model; token counts and cost are 0" in texts(ui.st.info)
    assert "✅ D001 · chars 120–143 · “Total due: EUR 1,000.00”" in texts(ui.st.expander)
    assert ui.st.code.call_args_list[0].args[0] == SCENARIO.documents[0].text
    captions = texts(ui.st.caption)
    assert "Retrieval: hybrid + rerank · generation: mock `extractive-mock` · decided by: model" in captions
    assert "does not prove that every claim in the answer follows" in captions
    assert "Source text: 2 complete chunk(s), about" in captions and "rough estimate = characters / 3" in captions
    assert "not a token count or hard limit" in captions and "chunks are never shortened" in captions
    assert "includes the index compatibility and freshness checks" in captions
    assert "Latency: retrieval 12 ms (includes the index" in captions and "mock generation: no API call" in captions
    assert "from the API response" not in captions
    assert "estimated request size ≈ 1234 (actual usage has been about 1.4–1.6× this estimate)" in captions


def test_live_answer_shows_api_token_counts_and_cost(ui):
    ui.generation, ui.boxes["I"] = LIVE_LABEL, True
    show(ui, make_result(gen="live"))
    assert "1,500 in / 90 out tokens (from the API response) · est. cost $0.000195" in texts(ui.st.caption)
    ui.st.info.assert_not_called()


def test_answer_with_failed_citations_is_flagged_not_verified(ui):
    show(ui, make_result(problems=("1 of 1 citation(s) failed verification",)))
    error = texts(ui.st.error)
    assert "ANSWERED, but the citations failed verification — do not rely on this answer." in error
    assert "❌" in texts(ui.st.expander)
    ui.st.success.assert_not_called()


@pytest.mark.parametrize(
    "outcome, label",
    [("insufficient_evidence", "INSUFFICIENT EVIDENCE"), ("conflicting_evidence", "CONFLICTING EVIDENCE")],
)
def test_abstentions_are_warnings(ui, outcome, label):
    show(ui, make_result(outcome=outcome))
    assert f"**{label}** · all submitted citations structurally verified" in texts(ui.st.warning)
    ui.st.success.assert_not_called()


def test_abstention_without_citations_never_claims_verified_citations(ui):
    """Regression (F9): a citation-free abstention showed 'citations structurally verified'."""
    show(ui, make_result(outcome="insufficient_evidence", checks=[], answer_text="Not stated in the sources."))
    assert ui.result.citation_state == "no_citations"
    assert "**INSUFFICIENT EVIDENCE** · no citations (abstention)" in texts(ui.st.warning)
    assert "structurally verified" not in texts(ui.st.warning) + texts(ui.st.success)


def test_pipeline_abstention_explains_that_no_model_was_called(ui):
    show(
        ui,
        make_result(
            outcome="insufficient_evidence",
            decided_by="pipeline",
            hits=[],
            checks=[],
            answer_text="No source was retrieved; no model call was made.",
        ),
    )
    assert "decided before generation; no model call" in texts(ui.st.warning)
    assert "no model call" in texts(ui.st.caption) and "generation: not run" in texts(ui.st.caption)


@pytest.mark.parametrize(
    "outcome, error",
    [
        ("retrieval_failed", "retrieval failed: StaleIndexError: out of date"),
        ("generation_failed", "generation failed: expected one submit_answer call, got 0"),
    ],
)
def test_failures_name_their_stage(ui, outcome, error):
    show(
        ui,
        make_result(
            outcome=outcome, decided_by="error", error=error, gen=None if outcome == "retrieval_failed" else "live"
        ),
    )
    assert f"**{outcome.replace('_', ' ').upper()}** — {error}" in texts(ui.st.error)


def test_citation_of_an_unprovided_chunk_has_no_offsets(ui):
    bad = CitationCheck("made-up", "EUR 9.99", False, "chunk was not among the provided sources")
    show(ui, make_result(problems=("1 of 1 citation(s) failed verification",), checks=[bad]))
    assert "❌ ? · “EUR 9.99”" in texts(ui.st.expander)
    assert "chunk was not among the provided sources" in texts(ui.st.error)
    ui.st.code.assert_not_called()


def test_context_rows_show_inclusion_overlaps_and_skips():
    hits = [
        ranked(2, 1, 0, 120, dense_rank=1),
        ranked(2, 2, 100, 200, chunk=1, bm25_rank=1),
        ranked(2, 3, 0, 110, chunk=2),
        ranked(0, 4, dense_rank=4, rerank_score=1.23456),
    ]
    result = make_result(hits=hits, budget=80)
    rows = answers_ui.rag_context_rows(result)
    assert [(r["Rank"], r["Source"], r["In context"], r["Chars sent"]) for r in rows] == [
        (1, "S1", "yes", "0–120"),
        (2, "S2", "yes (shares text with S1)", "100–200"),
        (3, "", "no (duplicate)", ""),
        (4, "", "no (budget)", ""),
    ]  # the overlapping chunk is sent whole, at its own offsets
    assert rows[2]["Est. tokens"] is None and rows[3]["Est. tokens"] > 0 and rows[3]["Rerank logit"] == 1.235
    assert (rows[1]["Dense rank"], rows[1]["BM25 rank"]) == (None, 1)


# ------------------------------------------------------------------- Agentic RAG


def agentic_result(monkeypatch, model, results, gen="mock", agent=AgentConfig(context_budget=100)):
    """A real AgenticResult over the RAG unit scenario: stubbed retrieval, scripted model."""

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        r = results.get(query, [])
        return RetrievalResult(mode, True, r, len(r), {"retrieval": 1.0, "total": 1.0})

    monkeypatch.setattr(agentic, "retrieve", fake_retrieve)
    monkeypatch.setattr(agentic, "preflight", lambda *a, **k: None)
    return agentic.ask_agentic(
        Retrieval("qdrant", "embedder", "R"),
        RAG_SCENARIO,
        "What is due?",
        agent=agent,
        generation=gen,
        settings=Settings(),
        model_client=model,
    )


def test_agentic_pipeline_runs_ask_agentic_with_the_app_limits(ui):
    ui.pipeline, ui.generation = AGENTIC, AGENTIC_MOCK
    render(ui, click=True)
    ((embedder, scenario, question, kw),) = ui.asked_agentic
    assert ui.asked == [] and (embedder, scenario, question) == ("EMBEDDER", "unit", "What is due?")
    assert kw["agent"] == AgentConfig(context_budget=3000) and (kw["top_k"], kw["candidates"], kw["mode"]) == (
        5,
        20,
        "hybrid",
    )
    assert "The model may search up to 5 times" in texts(ui.st.caption)
    ui.pipeline, ui.generation = STANDARD, MOCK_LABEL  # switching the pipeline hides the answer
    render(ui)
    assert "press Ask to run again" in texts(ui.st.caption) and len(ui.asked_agentic) == 1


def test_agentic_live_consent_covers_all_calls(ui):
    ui.pipeline, ui.generation = AGENTIC, AGENTIC_LIVE
    render(ui)
    assert ui.st.checkbox.call_args_list[-1].args[0].startswith("I allow up to 6 live API calls to `claude-haiku-5-5`")
    assert ui.st.checkbox.call_args_list[-1].kwargs["key"].startswith("rag_live_agentic_unit_run_")
    assert ask_disabled(ui)


def test_agentic_result_shows_the_search_timeline_evidence_and_usage(ui, monkeypatch):
    s1, s2 = rag_ranked("D009", 100, 200, 1, chunk=1), rag_ranked("D009", 0, 130, 2, chunk=0)
    inside, late = rag_ranked("D009", 110, 190, 1, chunk=5), rag_ranked("D009", 180, 300, 2, chunk=2)
    model = Model(
        message(search("rows")),
        message(search("rows")),
        message(search("balances", "memo")),
        message(answer(cites=[(s2.hit.chunk_id, LONG[85:115])])),
    )
    result = agentic_result(monkeypatch, model, {"rows": [s1, s2], "balances": [inside, late]})
    ui.pipeline, ui.generation = AGENTIC, AGENTIC_MOCK
    show(ui, result)
    assert "**ANSWERED** · all submitted citations structurally verified" in texts(ui.st.success)
    assert "scripted stand-in" in texts(ui.st.info)
    expanders = texts(ui.st.expander)
    assert "#1 · model call 1 · retrieved · “rows” · filter: none" in expanders
    assert (
        "#2 · model call 2 · repeated" in expanders
        and "#3 · model call 3 · retrieved · “balances” · filter: memo" in (expanders)
    )
    assert "Repeated search: identical to #1" in texts(ui.st.warning)
    assert [r["Shown to the model"] for r in answers_ui.search_rows(result.searches[0], result)] == [
        "new excerpt S1",
        "new excerpt S2 (shares text with S1)",
    ]
    assert [r["Shown to the model"] for r in answers_ui.search_rows(result.searches[2], result)] == [
        "already shown as S1",
        "not shown (evidence budget exhausted)",
    ]
    assert [(r["Source"], r["From search"], r["Shares text with"]) for r in answers_ui.evidence_rows(result)] == [
        ("S1", 1, ""),
        ("S2", 1, "S1"),
    ]
    captions = texts(ui.st.caption)
    assert "hidden reasoning is not available and is not shown" in captions
    assert "stopped because: the model submitted an answer" in captions
    assert "2 excerpt(s), about 78 of 100 estimated tokens" in captions
    assert "Model calls 4/6 · searches executed 2/5 (3 requested) · tool calls 4 · mock: no API call" in captions


def test_agentic_failures_and_limits_are_never_shown_as_answers(ui, monkeypatch):
    text = {"type": "text", "text": "hmm"}
    ui.pipeline, ui.generation = AGENTIC, AGENTIC_MOCK
    show(ui, agentic_result(monkeypatch, Model(message(text, stop="end_turn"), message(text, stop="end_turn")), {}))
    assert "**GENERATION FAILED** — generation failed: the model stopped without submitting an answer" in texts(
        ui.st.error
    )
    assert "The model made no search." in texts(ui.st.caption)
    ui.st.reset_mock()
    ui.generation, ui.boxes["I"] = AGENTIC_LIVE, True
    show(
        ui,
        agentic_result(monkeypatch, Model(message(search("rows"))), {}, gen="live", agent=AgentConfig(max_llm_calls=1)),
    )
    assert "**LIMIT REACHED** — stopped at the max llm calls limit" in texts(ui.st.error)
    ui.st.success.assert_not_called()
    captions = texts(ui.st.caption)
    assert "stopped because: model call limit reached" in captions
    assert "1,200 in / 80 out tokens (from the API responses)" in captions


def test_undelivered_excerpts_are_shown_apart_and_never_as_evidence(ui, monkeypatch):
    s1 = rag_ranked("D009", 100, 200, 1, chunk=1)
    model = Model(message(search("rows")), TimeoutError("slow"))
    result = agentic_result(monkeypatch, model, {"rows": [s1]})
    ui.pipeline, ui.generation = AGENTIC, AGENTIC_MOCK
    show(ui, result)
    assert "1 retrieved excerpt(s) never reached the model" in texts(ui.st.warning)
    assert [r["Shown to the model"] for r in answers_ui.search_rows(result.searches[0], result)] == [
        "retrieved as S1, never delivered (the run ended first)"
    ]
    assert answers_ui.evidence_rows(result) == []


# ----------------------------------------------------------------------------- LangGraph Agentic RAG


def test_langgraph_pipeline_runs_ask_langgraph_and_shows_graph_events(ui, monkeypatch):
    agentic_result(monkeypatch, Model(), {})  # installs the stubbed retrieval
    result = langgraph_agentic.ask_langgraph(
        Retrieval("qdrant", "embedder"),
        RAG_SCENARIO,
        "What is due?",
        generation="mock",
        settings=Settings(),
        model_client=Model(message(search("rows")), message(answer("insufficient_evidence", "Not stated."))),
    )
    asked = []
    ui.answer_with["langgraph"] = lambda kw: asked.append(kw) or result
    ui.pipeline, ui.generation = LANGGRAPH, AGENTIC_MOCK
    render(ui, click=True)
    assert len(asked) == 1 and ui.asked_agentic == [] and asked[0]["agent"] == AgentConfig(context_budget=3000)
    captions = texts(ui.st.caption)
    assert "orchestrated by a LangGraph StateGraph" in captions and "The model may search up to 5 times" in captions
    assert "They are not the model's reasoning" in captions
    dot = ui.st.graphviz_chart.call_args.args[0]
    assert '"run_searches" [label="run_searches", style="rounded,filled"' in dot
    assert '"nudge" [label="nudge"];' in dot  # a node that did not run stays plain
    assert [r["Graph node"] for r in answers_ui.graph_event_rows(result)] == [
        "check_limits",
        "call_model",
        "run_searches",
        "check_limits",
        "call_model",
        "accept_answer",
        "finalize",
    ]
    assert "graph TD;" in ui.st.code.call_args.args[0]  # Mermaid source, generated locally


def test_langgraph_live_consent_is_separate_and_reruns_never_ask(ui):
    ui.pipeline, ui.generation = LANGGRAPH, AGENTIC_LIVE
    render(ui)
    consent = ui.st.checkbox.call_args_list[-1]
    assert consent.args[0].startswith("I allow up to 6 live API calls")
    assert consent.kwargs["key"].startswith("rag_live_langgraph_unit_run_")
    assert ask_disabled(ui) and ui.asked_agentic == [] and ui.asked == []


def test_mcp_backend_runs_langgraph_through_the_stdio_server(ui, monkeypatch):
    """The MCP choice launches the server for this run with the tab's retrieval settings and the app's Qdrant."""
    agentic_result(monkeypatch, Model(), {})
    result = langgraph_agentic.ask_langgraph(
        Retrieval("qdrant", "embedder"),
        RAG_SCENARIO,
        "What is due?",
        generation="mock",
        settings=Settings(),
        model_client=Model(message(search("rows")), message(answer("insufficient_evidence", "Not stated."))),
    )
    result.retrieval_backend = "mcp (stdio)"
    result.backend_calls = [
        {"tool": "search_documents", "query": "rows", "doc_type": None, "status": "ok", "hits": ["c1"], "ms": 12.5}
    ]
    launched, asked = [], []

    class FakeMcp:
        def __init__(self, target, scenario, config):
            launched.append((target, scenario.name))
            assert config == common_ui.expected_config(
                mode="hybrid", top_k=5, candidates=20, rerank=True, index="qdrant"
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            launched.append("closed")

    patch_ui(monkeypatch, McpRetrieval=FakeMcp)
    patch_ui(monkeypatch, server_parameters=lambda name, config, url: ("params", name, config.index, url))
    patch_ui(monkeypatch, missing_models=lambda mode, rerank, index: [])
    ui.load_error = OSError("the app must not load local models for the MCP backend")
    ui.answer_with["langgraph"] = lambda kw: asked.append(kw) or result
    ui.pipeline, ui.generation, ui.backend = LANGGRAPH, AGENTIC_MOCK, MCP_BACKEND
    render(ui, click=True)
    (target, scenario), closed = launched
    assert target == ("params", "unit", "qdrant", common_ui.qdrant_url()) and "Could not load" not in texts(ui.st.error)
    assert closed == "closed" and isinstance(asked[0]["retrieval_backend"], FakeMcp)
    assert "Retrieval backend: mcp (stdio)" in texts(ui.st.caption)
    assert answers_ui.backend_call_rows(result) == [
        {
            "Call": 1,
            "MCP tool": "search_documents",
            "Query": "rows",
            "Filter": "",
            "Status": "ok",
            "Chunks returned": 1,
            "ms": 12.5,
        }
    ]


def test_mcp_readiness_follows_the_server_requirements(ui, monkeypatch):
    seen = []
    patch_ui(
        monkeypatch,
        missing_models=lambda mode, rerank, index: seen.append((mode, rerank, index)) or ["embedding model"],
    )
    ui.pipeline, ui.generation, ui.backend = LANGGRAPH, AGENTIC_MOCK, MCP_BACKEND
    ui.model_cached = ui.reranker_cached = True  # the local cache state does not decide for MCP
    render(ui)
    assert seen == [("hybrid", True, "qdrant")] and ask_disabled(ui)


# ---------------------------------------------- one-use live authorization for stateless RAG (review 12.1 F6)


def consent_keys(ui):
    return [c.kwargs["key"] for c in ui.st.checkbox.call_args_list if c.args[0].startswith("I allow")]


@pytest.mark.parametrize(
    "pipeline, generation", [(STANDARD, LIVE_LABEL), (AGENTIC, AGENTIC_LIVE), (LANGGRAPH, AGENTIC_LIVE)]
)
def test_each_paid_run_uses_up_its_confirmation(ui, monkeypatch, pipeline, generation):
    ui.pipeline, ui.generation, ui.boxes["I"] = pipeline, generation, True
    render(ui, click=True)
    assert len(ui.asked) + len(ui.asked_agentic) == 1 and ui.st.session_state[common_ui.CONSENT_NONCE] == 1
    first = consent_keys(ui)[-1]
    ui.st.checkbox.reset_mock()
    ui.boxes["I"] = False  # what Streamlit shows next: a new, unchecked confirmation
    render(ui, click=True)
    assert consent_keys(ui)[-1] != first and ask_disabled(ui)
    assert len(ui.asked) + len(ui.asked_agentic) == 1  # no second paid run without a fresh confirmation


def test_changed_settings_or_question_need_a_fresh_confirmation(ui):
    ui.generation = LIVE_LABEL
    render(ui)
    keys = {consent_keys(ui)[-1]}
    for change in (
        lambda: ui.numbers.update({"Final top-k": 3}),
        lambda: setattr(ui, "method", "Dense"),
        lambda: setattr(ui, "question", "Something else?"),
    ):
        change()
        ui.st.checkbox.reset_mock()
        render(ui)
        keys.add(consent_keys(ui)[-1])
    assert len(keys) == 4  # a confirmation given for other settings never applies


def test_a_click_without_a_confirmation_runs_nothing(ui):
    ui.generation = LIVE_LABEL
    render(ui, click=True)  # a button marked disabled cannot authorize anything, even if a click arrives
    assert ui.asked == [] and common_ui.CONSENT_NONCE not in ui.st.session_state


def test_mock_runs_never_consume_a_confirmation(ui):
    render(ui, click=True)
    assert len(ui.asked) == 1 and common_ui.CONSENT_NONCE not in ui.st.session_state and consent_keys(ui) == []
