"""Result views shared by the RAG tab, conversation threads and the multi-agent review: answers, citations, the agentic search trajectory, evidence and LangGraph events."""

from __future__ import annotations

import streamlit as st

from ledger_wizard.rag.agentic import AgenticResult, SearchRecord
from ledger_wizard.rag.langgraph_agentic import LangGraphResult, graph_dot, graph_mermaid
from ledger_wizard.rag.pipeline import RagResult
from ledger_wizard.ui.common import num

OUTCOME_LABEL = {
    "answered": "ANSWERED",
    "insufficient_evidence": "INSUFFICIENT EVIDENCE",
    "conflicting_evidence": "CONFLICTING EVIDENCE",
}

TERMINATION_LABEL = {
    "submitted": "the model submitted an answer",
    "max_llm_calls": "model call limit reached",
    "token_budget": "API token budget reached",
    "max_tokens": "a response was cut off at max_tokens",
    "no_tool_call": "the model stopped without answering",
    "api_error": "API error",
    "retrieval_failed": "retrieval failed",
    "invalid_tool_call": "the model returned a malformed tool call",
}


def rag_context_rows(result: RagResult) -> list[dict]:
    """The retrieved chunks and what happened to each in context construction."""
    sources = {s.chunk_id: s for s in result.context.sources}
    skipped = {s.chunk_id: s for s in result.context.skipped}
    rows = []
    for h in result.retrieval.hits:
        s, k = sources.get(h.hit.chunk_id), skipped.get(h.hit.chunk_id)
        rows.append(
            {
                "Rank": h.rank,
                "Source": s.label if s else "",
                "Document": h.hit.doc_id,
                "Type": h.hit.doc_type or "",
                "Chars sent": f"{s.char_start}–{s.char_end}" if s else "",
                "In context": (f"yes (shares text with {', '.join(s.overlaps)})" if s.overlaps else "yes")
                if s
                else f"no ({k.reason})",
                "Est. tokens": s.estimated_tokens if s else (k.estimated_tokens or None),
                "Score": round(h.score, 4),
                "Dense rank": h.dense_rank,
                "BM25 rank": h.bm25_rank,
                "Rerank logit": num(h.rerank_score, 3),
            }
        )
    return rows


def render_rag_result(result: RagResult) -> None:
    st.markdown(f"**Question:** {result.question}")
    gen = result.generation
    st.caption(
        f"Retrieval: {result.mode}{' + rerank' if result.reranked else ''} · generation: "
        f"{f'{gen.mode} `{gen.model}`' if gen else 'not run'} · decided by: {result.decided_by}"
    )
    render_answer(result)
    if gen and gen.mode == "mock":
        st.info(
            "Mock generation: a deterministic extractive stand-in that quotes the best-matching source line. "
            "It is not a language model; token counts and cost are 0."
        )
    render_citations(result)

    if result.retrieval is not None:
        st.markdown("**Retrieved context**")
        st.dataframe(rag_context_rows(result), hide_index=True)
        ctx = result.context
        st.caption(
            f"Source text: {len(ctx.sources)} complete chunk(s), about {ctx.estimated_tokens} estimated "
            f"tokens of a {ctx.budget} estimated-token budget (rough estimate = characters / 3, not a token "
            "count or hard limit). A chunk that does not fit is left out whole; chunks are never shortened."
        )
    t = result.timings_ms
    if gen is None:
        tokens = "no model call"
    elif gen.mode == "mock":
        tokens = "mock generation: no API call, 0 tokens, $0"
    else:
        tokens = (
            f"{gen.input_tokens:,} in / {gen.output_tokens:,} out tokens (from the API response) · "
            f"est. cost ${gen.est_cost_usd:.6f}"
        )
    st.caption(
        f"Latency: retrieval {t.get('retrieval', 0):.0f} ms (includes the index compatibility and freshness "
        f"checks) · generation {t.get('generation', 0):.0f} ms · total {t.get('total', 0):.0f} ms · {tokens} · "
        f"estimated request size ≈ {result.prompt_estimated_tokens} (actual usage has been about 1.4–1.6× "
        "this estimate)."
    )


def render_answer(result: RagResult) -> None:
    """The outcome banner and the answer, shared by Standard and Agentic RAG."""
    if result.outcome in ("retrieval_failed", "generation_failed", "limit_reached"):
        st.error(f"**{result.outcome.replace('_', ' ').upper()}** — {result.error}")
    else:
        label = OUTCOME_LABEL[result.outcome]
        if result.decided_by == "pipeline":
            st.warning(f"**{label}** (decided before generation; no model call) — {result.answer.answer}")
        elif result.citation_problems:
            st.error(
                f"**{label}, but the citations failed verification — do not rely on this answer.** "
                + " ".join(result.citation_problems)
            )
            st.markdown(f"> {result.answer.answer}")
        else:
            state = (
                "all submitted citations structurally verified"
                if result.citation_state == "verified"
                else "no citations (abstention)"
            )
            (st.success if result.outcome == "answered" else st.warning)(f"**{label}** · {state}")
            st.markdown(f"> {result.answer.answer}")


def render_citations(result: RagResult) -> None:
    if result.citations:
        st.markdown("**Citations**")
        for c in result.citations:
            where = f"{c.doc_id} · chars {c.char_start}–{c.char_end}" if c.char_start is not None else (c.doc_id or "?")
            with st.expander(f"{'✅' if c.verified else '❌'} {where} · “{c.quote[:80]}”"):
                if c.problem:
                    st.error(c.problem)
                source = result.context.source(c.chunk_id)
                if source:
                    st.code(source.text, language=None)
                st.json({"chunk_id": c.chunk_id, "quote": c.quote, "verified": c.verified})
    if result.answer is not None and result.decided_by == "model":
        st.caption(
            "Citation verification is structural: the chunk was provided and the quote occurs at the stated "
            "offsets of the current document. It does not prove that every claim in the answer follows from "
            "the quotes."
        )


def search_rows(record: SearchRecord, result: AgenticResult) -> list[dict]:
    """The hits of one agentic search and what the model was shown of each."""
    rows = []
    for h in record.retrieval.hits:
        c = h.hit
        source = next(
            (
                s
                for s in result.context.sources + result.undelivered
                if s.doc_id == c.doc_id and s.char_start <= c.char_start and c.char_end <= s.char_end
            ),
            None,
        )
        if c.chunk_id in record.omitted_for_budget:
            shown = "not shown (evidence budget exhausted)"
        elif source.label in record.undelivered:
            shown = f"retrieved as {source.label}, never delivered (the run ended first)"
        elif source.label in record.delivered:
            shown = f"new excerpt {source.label}" + (
                f" (shares text with {', '.join(source.overlaps)})" if source.overlaps else ""
            )
        else:
            shown = f"already shown as {source.label}"
        rows.append(
            {
                "Rank": h.rank,
                "Document": c.doc_id,
                "Type": c.doc_type or "",
                "Chars": f"{c.char_start}–{c.char_end}",
                "Shown to the model": shown,
                "Excerpt": " ".join(c.text.split())[:120],
                "Score": round(h.score, 4),
            }
        )
    return rows


def evidence_rows(result: AgenticResult) -> list[dict]:
    """Every excerpt delivered to the model during the run (the citable evidence)."""
    first = {label: s.number for s in result.searches for label in s.delivered}
    return [
        {
            "Source": s.label,
            "From search": first.get(s.label),
            "Document": s.doc_id,
            "Type": s.doc_type or "",
            "Chars": f"{s.char_start}–{s.char_end}",
            "Est. tokens": s.estimated_tokens,
            "Shares text with": ", ".join(s.overlaps),
        }
        for s in result.context.sources
    ]


def graph_event_rows(result: LangGraphResult) -> list[dict]:
    return [{"Step": e["step"], "Graph node": e["node"], "What the node did": e["detail"]} for e in result.events]


def backend_call_rows(result: LangGraphResult) -> list[dict]:
    return [
        {
            "Call": i,
            "MCP tool": c["tool"],
            "Query": c["query"],
            "Filter": c["doc_type"] or "",
            "Status": c.get("status", ""),
            "Chunks returned": len(c.get("hits", [])),
            "ms": c.get("ms"),
        }
        for i, c in enumerate(result.backend_calls, 1)
    ]


def render_graph(result: LangGraphResult, graph=None, executed: set[str] = frozenset()) -> None:
    """The graph and its events. ``graph`` = the stateful graph for conversation turns (``executed`` adds the
    recording, review and publication nodes known from the persisted status)."""
    st.markdown("**LangGraph execution**")
    st.caption(
        f"Retrieval backend: {result.retrieval_backend}. With MCP, every search below went to the stdio server "
        "as a search_documents tool call; evidence, budgets and citation checks stayed in this app."
    )
    if result.backend_calls:
        st.dataframe(backend_call_rows(result), hide_index=True)
    st.caption(
        "Graph-node execution events streamed by LangGraph: which node ran, in order, and what it did. They "
        "are not the model's reasoning, which is not available and not shown. Nodes that ran are shaded; "
        "dashed edges are conditional."
    )
    st.graphviz_chart(graph_dot({e["node"] for e in result.events} | set(executed), graph))
    st.dataframe(graph_event_rows(result), hide_index=True)
    with st.expander("Mermaid source of the graph (generated locally)"):
        st.code(graph_mermaid(graph), language=None)


def render_agentic_result(result: AgenticResult) -> None:
    st.markdown(f"**Question:** {result.question}")
    gen, cfg = result.generation, result.config
    st.caption(
        f"Agentic RAG · each search: {result.mode}{' + rerank' if result.reranked else ''}, top-k "
        f"{cfg['top_k']} of {cfg['candidates']} candidates (fixed by the app) · generation: {gen.mode} "
        f"`{gen.model}` · stopped because: {TERMINATION_LABEL.get(result.termination, result.termination)}"
    )
    render_answer(result)
    if gen.mode == "mock":
        st.info(
            "Mock generation: a deterministic scripted stand-in (it searches with the question, searches again "
            "with its keywords, then quotes the best-matching excerpt). It is not a language model; token counts "
            "and cost are 0."
        )
    render_citations(result)

    st.markdown("**Search timeline**")
    st.caption(
        "Each search the model requested, in order, and what the tool returned. Only tool calls and tool "
        "results are shown; the model's hidden reasoning is not available and is not shown."
    )
    if not result.searches:
        st.caption("The model made no search.")
    for s in result.searches:
        title = (
            f"#{s.number} · model call {s.llm_call} · {s.status} · “{s.query[:80]}” · filter: {s.doc_type or 'none'}"
        )
        with st.expander(title):
            if s.repeat_of is not None:
                st.warning(
                    f"Repeated search: identical to #{s.repeat_of} (same query and filter); not retrieved again."
                )
            if s.note:
                st.caption(s.note)
            if s.retrieval is not None and s.retrieval.hits:
                st.dataframe(search_rows(s, result), hide_index=True)
    st.markdown("**Accumulated evidence shown to the model**")
    ctx = result.context
    if result.undelivered:
        st.warning(
            f"{len(result.undelivered)} retrieved excerpt(s) never reached the model because the run ended "
            f"before their tool results were sent ({', '.join(s.label for s in result.undelivered)}). "
            "They are not counted as delivered and cannot be cited."
        )
    if ctx.sources:
        st.dataframe(evidence_rows(result), hide_index=True)
    st.caption(
        f"{len(ctx.sources)} excerpt(s), about {ctx.estimated_tokens} of {ctx.budget} estimated tokens "
        "(characters / 3), cumulative over all searches. Excerpts are whole chunks, each shown once; a chunk "
        "that does not fit is not shown and cannot be cited. Citations are checked against this evidence only."
    )
    executed = sum(s.status in ("retrieved", "no_terms", "failed") for s in result.searches)
    tokens = (
        "mock: no API call, 0 tokens, $0"
        if gen.mode == "mock"
        else f"{gen.input_tokens:,} in / {gen.output_tokens:,} out tokens (from the API responses) · est. cost "
        f"${gen.est_cost_usd:.6f}"
    )
    t = result.timings_ms
    st.caption(
        f"Model calls {result.llm_calls}/{cfg['max_llm_calls']} · searches executed {executed}/"
        f"{cfg['max_searches']} ({len(result.searches)} requested) · tool calls {result.tool_calls} · {tokens} "
        f"(token budget {cfg['token_budget']:,}, checked before each call) · latency: retrieval "
        f"{t.get('retrieval', 0):.0f} ms · generation {t.get('generation', 0):.0f} ms · total "
        f"{t.get('total', 0):.0f} ms"
    )
