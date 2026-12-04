"""The multi-agent review tab: an offline demonstration with scripted or stand-in models."""

from __future__ import annotations

import streamlit as st

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.langgraph_agentic import graph_dot
from ledger_wizard.rag.multi_agent import WORKFLOW, MultiAgentResult, ask_multi_agent, workflow_mermaid
from ledger_wizard.rag.multi_agent_demos import DEMOS
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import is_model_cached
from ledger_wizard.retrieval.rerank import is_reranker_cached
from ledger_wizard.retrieval.search import DEFAULT_TOP_K, RetrievalSettings
from ledger_wizard.ui.answers import graph_event_rows, render_answer, render_citations
from ledger_wizard.ui.common import build_retrieval

MULTI_AGENT_KEY = "multi_agent_result"

OWN_QUESTION = "Your question (offline stand-ins: mock researcher and mock reviewer)"

PUBLISH_NOTE = "Reviewer approval is not proof of correctness and not a human approval."


def multi_agent_usage_rows(result: MultiAgentResult) -> list[dict]:
    return [
        {
            "Role": role,
            "Model calls": u["model_calls"],
            "Searches": u.get("searches", ""),
            "Input tokens": u["input_tokens"],
            "Output tokens": u["output_tokens"],
            "Est. cost (USD)": u["est_cost_usd"],
            "Generation latency (ms)": u.get("latency_ms"),
        }
        for role, u in result.usage_by_role.items()
    ]


def multi_agent_review_rows(result: MultiAgentResult) -> list[dict]:
    return [
        {
            "Round": r["round"],
            "Decision": r.get("decision", "invalid"),
            "Explanation": r.get("explanation", ""),
            "Missing evidence": "; ".join(r.get("missing_evidence", [])),
            "Unsupported claims": "; ".join(r.get("unsupported_claims", [])),
            "Revision feedback": r.get("revision_feedback", ""),
            "Problem": r.get("problem", ""),
        }
        for r in result.reviews
    ]


def render_multi_agent(scenario: Scenario, settings: Settings, client, chunking: ChunkingConfig) -> None:
    st.caption(
        "A researcher (the LangGraph agent above, unchanged) answers; a reviewer (a separate model role with "
        "its own prompt and a strict submit_review tool) accepts, asks for one revision or holds; a "
        "deterministic supervisor (plain code, not a model) decides. Limits are shared by both roles. Local "
        "in-process retrieval only; no conversation threads or human-review interrupts."
    )
    st.info(
        "Offline demonstration: no API call. The researcher is a deterministic stand-in and the reviewer a "
        "deterministic stand-in or scripted responses, so this shows orchestration (routing, the one revision, "
        "the citation gate, the shared budget), not model intelligence or answer quality."
    )
    demos = {f"Scripted: {d.title}": d for d in DEMOS if d.scenario == scenario.name}
    choice = st.radio("Demonstration", [OWN_QUESTION, *demos], key=f"ma_demo_{scenario.name}")
    demo = demos.get(choice)
    if demo is None:
        question = st.text_input("Question", key=f"ma_question_{scenario.name}").strip()
    else:
        question = demo.question
        st.markdown(f"**Question:** {question} · scripted reviewer responses, expected end: `{demo.expected}`")
    rerank = is_reranker_cached()
    ready = is_model_cached()
    if not ready:
        st.info(
            "The embedding model is not in the local cache. Allow its one-time download in the 🔎 Semantic search tab."
        )
    if st.button("Run the multi-agent workflow", type="primary", disabled=not ready):
        if not question:
            st.warning("Enter a question.")
        else:
            try:
                rsettings = RetrievalSettings(top_k=demo.top_k if demo else DEFAULT_TOP_K, chunking=chunking)
                retrieval = build_retrieval(client, "local", rsettings, rerank)
            except Exception as exc:
                st.error(f"Could not load a model: {type(exc).__name__}: {exc}")
            else:
                kw = {"limits": demo.limits, "model_client": demo.client()} if demo else {}
                result = ask_multi_agent(retrieval, scenario, question, generation="mock", settings=settings, **kw)
                st.session_state[MULTI_AGENT_KEY] = {
                    "scenario": scenario.name,
                    "choice": choice,
                    "question": question,
                    "result": result,
                }
    stored = st.session_state.get(MULTI_AGENT_KEY)
    if stored and (stored["scenario"], stored["choice"], stored["question"]) == (scenario.name, choice, question):
        _render_multi_agent_result(stored["result"])


def _render_multi_agent_result(result: MultiAgentResult) -> None:
    if result.published:
        st.success(f"**PUBLISHED** (`{result.termination}`). {PUBLISH_NOTE}")
        render_answer(result)
        render_citations(result)
    else:
        st.error(
            f"**NOT PUBLISHED** (`{result.termination}`): {result.error}. The candidates below are kept for "
            "diagnostics only."
        )
    st.markdown("**Route through the supervisor graph**")
    st.graphviz_chart(graph_dot(set(result.route), WORKFLOW))
    st.dataframe(graph_event_rows(result), hide_index=True)
    for c in result.candidates:
        with st.expander(
            f"Round {c['round']} candidate: {c['status'] or c['termination']} · citation check "
            f"{c['citation_state']} · {c['model_calls']} model call(s), {c['searches']} search(es)"
        ):
            st.markdown(f"> {c['answer'] or c['error']}")
            if c["citation_problems"]:
                st.error("Citation check: " + " ".join(c["citation_problems"]))
            st.dataframe(
                [
                    {"Chunk": x["chunk_id"], "Quote": x["quote"], "Verified": x["verified"], "Problem": x["problem"]}
                    for x in c["citation_checks"]
                ],
                hide_index=True,
            )
    if result.reviews:
        st.markdown("**Reviewer decisions and feedback**")
        st.dataframe(multi_agent_review_rows(result), hide_index=True)
    st.markdown(
        "**Usage per role** (limits shared by both roles: "
        + ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in result.limits.items())
        + ")"
    )
    st.dataframe(multi_agent_usage_rows(result), hide_index=True)
    st.caption(
        f"Workflow wall clock {result.timings_ms.get('total', 0):,.0f} ms (retrieval, both roles' model calls "
        "and orchestration); generation latency above counts model calls only."
    )
    with st.expander("Structured handoffs between the roles"):
        st.json(result.handoffs)
    with st.expander("Mermaid source of the supervisor graph (generated locally)"):
        st.code(workflow_mermaid(), language=None)
