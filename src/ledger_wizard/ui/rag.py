"""The question-answering tab: pipeline, retrieval, memory and generation choices, the live-run confirmation, and one run through ``rag.dispatch.answer`` (or a conversation thread)."""

from __future__ import annotations

import dataclasses
import hashlib
import json

import streamlit as st

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.mcp_retrieval.server import missing_models
from ledger_wizard.rag.agentic import AgenticResult
from ledger_wizard.rag.context import DEFAULT_CONTEXT_BUDGET
from ledger_wizard.rag.dispatch import answer
from ledger_wizard.rag.langgraph_agentic import LangGraphResult
from ledger_wizard.rag.pipeline import Generation
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import is_model_cached
from ledger_wizard.retrieval.rerank import is_reranker_cached
from ledger_wizard.retrieval.search import DEFAULT_CANDIDATES, DEFAULT_TOP_K
from ledger_wizard.retrieval.store import MAX_TOP_K
from ledger_wizard.ui.answers import render_agentic_result, render_graph, render_rag_result
from ledger_wizard.ui.common import (
    AGENT,
    MODE_LABELS,
    build_retrieval,
    consent_key,
    get_qdrant,
    mcp_backend,
    qdrant_url,
    retrieval_settings,
    scenario_index_status,
    spend_consent,
)
from ledger_wizard.ui.conversation import render_conversation
from ledger_wizard.ui.multi_agent import render_multi_agent

RAG_KEY = "rag_result"

GENERATION_LABELS: dict[str, Generation] = {
    "Mock (offline, extractive stand-in; no API call)": "mock",
    "Live (Claude; one API call, costs apply)": "live",
}

PIPELINE_LABELS = {
    "Standard RAG (fixed pipeline: one retrieval with the question, one model call)": "standard",
    "Agentic RAG (the model writes its own searches, then answers)": "agentic",
    "LangGraph Agentic RAG (the same agent as an explicit LangGraph graph with ChatAnthropic)": "langgraph",
    "Multi-agent review (opt-in, offline demonstration: researcher, reviewer and a deterministic supervisor)": "multi_agent",
}

BACKEND_LABELS = {
    "Local (in-process retrieval)": "local",
    "MCP server (stdio subprocess, same retrieval behind the Model Context Protocol)": "mcp",
}

MEMORY_LABELS = {"Stateless (default)": False, "Conversation thread (memory, checkpoints)": True}

AGENTIC_GENERATION_LABELS: dict[str, Generation] = {
    "Mock (offline, scripted stand-in: two searches, then an extractive answer; no API call)": "mock",
    f"Live (Claude; up to {AGENT.max_llm_calls} API calls, costs apply)": "live",
}


def consent_tag(params: dict) -> str:
    """A short fingerprint of everything a paid run depends on: changing any of it needs a fresh confirmation."""
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]


def render_rag(scenario: Scenario, settings: Settings) -> None:
    chunking = ChunkingConfig()
    st.caption(
        "Question answering over this scenario's indexed documents: retrieve → build a budgeted context → one "
        "generation call with a structured, cited answer → deterministic citation checks. It never creates, "
        "changes or approves accounting entries."
    )
    pipeline = PIPELINE_LABELS[st.radio("Pipeline", list(PIPELINE_LABELS), key=f"rag_pipeline_{scenario.name}")]
    agentic = pipeline in ("agentic", "langgraph")
    backend, stateful = "local", False
    if pipeline == "langgraph":
        st.caption(
            "Same tools, prompt, limits and evidence rules as native Agentic RAG, orchestrated by a LangGraph "
            "StateGraph; ChatAnthropic builds the requests. Mock mode sends nothing."
        )
        backend = BACKEND_LABELS[
            st.radio("Retrieval backend", list(BACKEND_LABELS), horizontal=True, key=f"rag_backend_{scenario.name}")
        ]
        stateful = MEMORY_LABELS[
            st.radio("Memory", list(MEMORY_LABELS), horizontal=True, key=f"rag_memory_{scenario.name}")
        ]
    client, problem = None, ""  # retrieval readiness: required for new questions only
    try:
        client = get_qdrant()
        client.get_collections()
    except Exception as exc:
        problem = f"Qdrant is not reachable at {qdrant_url()} ({type(exc).__name__}). See docs/VECTOR_SEARCH_SETUP.md."
        if not stateful:
            st.error(problem)
            return
    else:
        status = scenario_index_status(client, scenario, chunking)
        if status is None:
            problem = "the index status could not be read (see the error above)."
        elif status.state != "indexed":
            problem = (
                f"`{scenario.name}` is not indexed or the index is out of date. Index it in the 🔎 Semantic "
                "search tab first."
            )
        if problem and not stateful:
            if status is not None:
                st.warning(problem)
            return

    if pipeline == "multi_agent":
        render_multi_agent(scenario, settings, client, chunking)
        return
    if agentic:
        st.caption(
            f"The model may search up to {AGENT.max_searches} times (query and document-type filter of its "
            f"choice) within {AGENT.max_llm_calls} model calls and an API token budget of "
            f"{AGENT.token_budget:,}; the retrieval method, reranking, top-k and candidate depth below are "
            "fixed by the app. The context budget is cumulative over all searches."
        )
    question = st.text_input("Question", key=f"rag_question_{scenario.name}")
    mode = MODE_LABELS[
        st.radio("Retrieval method", list(MODE_LABELS), index=2, horizontal=True, key=f"rag_mode_{scenario.name}")
    ]
    rerank = st.checkbox("Rerank with the cross-encoder", value=True, key=f"rag_rerank_{scenario.name}")
    c1, c2, c3 = st.columns(3)
    top_k = int(
        c1.number_input(
            "Final top-k", min_value=1, max_value=20, value=DEFAULT_TOP_K, step=1, key=f"rag_top_k_{scenario.name}"
        )
    )
    candidates = int(
        c2.number_input(
            "Candidate depth",
            min_value=1,
            max_value=MAX_TOP_K,
            value=DEFAULT_CANDIDATES,
            step=1,
            key=f"rag_candidates_{scenario.name}",
        )
    )
    budget = int(
        c3.number_input(
            "Context budget (estimated tokens)",
            min_value=100,
            max_value=20000,
            value=DEFAULT_CONTEXT_BUDGET,
            step=100,
            key=f"rag_budget_{scenario.name}",
        )
    )
    labels = AGENTIC_GENERATION_LABELS if agentic else GENERATION_LABELS
    suffix = f"_{pipeline}" if agentic else ""
    generation = labels[st.radio("Answer generation", list(labels), key=f"rag_generation{suffix}_{scenario.name}")]
    params = {
        "scenario": scenario.name,
        "question": question.strip(),
        "mode": mode,
        "rerank": rerank,
        "top_k": top_k,
        "candidates": candidates,
        "budget": budget,
        "generation": generation,
        "pipeline": pipeline,
        "backend": backend,
    }
    calls = f"up to {AGENT.max_llm_calls} live API calls" if agentic else "one live API call"
    # One confirmation authorizes one paid run of exactly these settings: the key changes after each paid run and
    # with any setting (or the question), so an earlier confirmation never carries over. Mock needs none.
    live_allowed = generation == "mock" or st.checkbox(
        f"I allow {calls} to `{settings.model}` (thinking {settings.thinking}, effort {settings.effort}, "
        f"max_tokens {settings.max_tokens}) for {'this turn' if stateful else 'this run'}",
        value=False,
        key=consent_key(f"rag_live{suffix}_{scenario.name}_{'thread' if stateful else 'run'}_{consent_tag(params)}"),
    )
    if backend == "mcp":  # the server loads its own models (BM25 over the Qdrant index needs no embedding model)
        models_ready = not missing_models(mode, rerank, "qdrant")
    else:
        models_ready = (mode == "bm25" or is_model_cached()) and (not rerank or is_reranker_cached())
    if not models_ready:
        st.info(
            "A required model is not in the local cache. Allow its one-time download in the 🔎 Semantic search tab."
        )
    if stateful:
        render_conversation(
            scenario, settings, client, params, chunking, live_allowed and models_ready and not problem, problem
        )
        return

    if st.button("Ask", type="primary", disabled=not (live_allowed and models_ready)) and live_allowed:
        if not params["question"]:
            st.warning("Enter a question.")
        elif candidates < top_k:
            st.warning("Candidate depth must be at least the final top-k.")
        else:
            try:
                rsettings = retrieval_settings(params, chunking)
                retrieval = build_retrieval(client, backend, rsettings, rerank)
            except Exception as exc:
                st.error(f"Could not load a model: {type(exc).__name__}: {exc}")
            else:
                if generation == "live":
                    spend_consent()  # this confirmation is used up by this run, whatever its outcome
                agent = dataclasses.replace(AGENT, context_budget=budget)
                args = (pipeline, retrieval, scenario, params["question"])
                kw = dict(agent=agent, generation=generation, settings=settings)
                if backend == "mcp":  # the server uses the same Qdrant collection; launched for this run only
                    with mcp_backend(scenario, rsettings, rerank) as b:
                        result = answer(*args, retrieval_backend=b, **kw)
                else:
                    result = answer(*args, **kw)
                st.session_state[RAG_KEY] = {**params, "result": result}

    stored = st.session_state.get(RAG_KEY)
    if not stored or stored["scenario"] != scenario.name:
        return
    if any(stored.get(k) != v for k, v in params.items()):
        st.caption(
            "The question or settings changed since the last answer; press Ask to run again "
            "(nothing is sent automatically)."
        )
        return
    result = stored["result"]
    if isinstance(result, AgenticResult):
        render_agentic_result(result)
        if isinstance(result, LangGraphResult):
            render_graph(result)
    else:
        render_rag_result(result)
