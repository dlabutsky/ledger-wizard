"""The semantic search tab: indexing status, one query or a comparison of the retrieval methods, and the rank of the expected document for example queries."""

from __future__ import annotations

import streamlit as st

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import BgeEmbedder, default_cache_dir, is_model_cached
from ledger_wizard.retrieval.examples import ExampleQuery, examples_for, expected_rank
from ledger_wizard.retrieval.rerank import RERANK_DOWNLOAD_MB, RERANK_MODEL, is_reranker_cached
from ledger_wizard.retrieval.search import DEFAULT_CANDIDATES, DEFAULT_RRF_K, MODES, Mode, RetrievalResult, retrieve
from ledger_wizard.retrieval.store import COLLECTION, MAX_TOP_K, index_scenario
from ledger_wizard.ui.common import (
    MODE_LABELS,
    get_embedder,
    get_qdrant,
    get_reranker,
    num,
    qdrant_url,
    scenario_index_status,
)


def score_label(mode: Mode, reranked: bool) -> str:
    """What the final score means (scales differ between methods; none is a probability)."""
    if reranked:
        return "cross-encoder logit (orders passages for this query; not a probability)"
    return {
        "dense": "cosine similarity (−1…1)",
        "bm25": "BM25 score (unbounded, depends on the scenario's chunks)",
        "hybrid": "RRF score = Σ 1 / (k + rank) over dense and BM25",
    }[mode]


def empty_results_message(mode: Mode, doc_type: str | None) -> str:
    """Why a search returned nothing, for the selected method and filter."""
    where = f"among `{doc_type}` documents" if doc_type else "in this scenario"
    if mode == "bm25":
        return f"No results: BM25 found no chunk {where} that shares a search term with the query."
    # dense (and therefore hybrid) search always ranks every chunk that passes the filter
    return f"No results: there is no indexed chunk {where}."


def ranked_rows(result: RetrievalResult) -> list[dict]:
    """One row per final result, with every component score and rank that applies (None = not found by it)."""
    rows = []
    for h in result.hits:
        row = {
            "Rank": h.rank,
            "Document": h.hit.doc_id,
            "Type": h.hit.doc_type or "",
            "Chunk": h.hit.chunk_index,
            "Chars": f"{h.hit.char_start}–{h.hit.char_end}",
            "Score": round(h.score, 4),
        }
        if result.mode != "bm25":
            row |= {"Dense rank": h.dense_rank, "Cosine": num(h.dense_score, 4)}
        if result.mode != "dense":
            row |= {"BM25 rank": h.bm25_rank, "BM25": num(h.bm25_score, 3)}
        if result.mode == "hybrid":
            row["RRF"] = num(h.rrf_score, 4)
        if result.reranked:
            row["Rerank logit"] = num(h.rerank_score, 3)
        row["Text"] = " ".join(h.hit.text.split())[:100]
        rows.append(row)
    return rows


def comparison_rows(results: list[RetrievalResult], expected_doc_id: str | None) -> list[dict]:
    """One row per retrieval configuration for the same query."""
    rows = []
    for r in results:
        docs = [h.hit.doc_id for h in r.hits]
        row = {
            "Method": next(k for k, v in MODE_LABELS.items() if v == r.mode),
            "Rerank": "yes" if r.reranked else "no",
            "Results (best first)": " › ".join(docs) or "(none)",
        }
        if expected_doc_id:
            row[f"Rank of {expected_doc_id}"] = expected_rank(expected_doc_id, docs)  # None = not in the top-k
        t = r.timings_ms
        row |= {
            "Retrieval ms": round(t["retrieval"], 1),
            "Rerank ms": round(t.get("rerank", 0.0), 1),
            "Total ms": round(t["total"], 1),
        }
        rows.append(row)
    return rows


RESULTS_KEY = "semantic_results"

COMPARE_KEY = "semantic_comparison"


def rank_check(
    example: ExampleQuery | None, scenario: Scenario, query: str, doc_type: str | None, doc_ids: list[str]
) -> tuple[bool, int | None]:
    """(applicable, rank of the expected document). Applicable only for the unedited example query and a
    document-type filter that does not exclude the expected document."""
    if example is None or query.strip() != example.query:
        return False, None
    expected_type = next((d.doc_type for d in scenario.documents if d.doc_id == example.expected_doc_id), None)
    if doc_type is not None and doc_type != expected_type:
        return False, None
    return True, expected_rank(example.expected_doc_id, doc_ids)


def _request_problem(params: dict, status) -> str:
    if not params["query"]:
        return "Enter a query."
    if status.state != "indexed":
        return "Index (or reindex) this scenario first."
    if params["candidates"] < params["top_k"]:
        return "Candidate depth must be at least the final top-k."
    return ""


def _stored(key: str, params: dict, status, button: str):
    """Results stored for exactly these parameters and a current index, else None."""
    stored = st.session_state.get(key)
    if not stored or stored["scenario"] != params["scenario"]:
        return None  # never show another scenario's results
    if any(stored[k] != v for k, v in params.items()) or status.state != "indexed":
        st.caption(f"The search parameters or the index changed since the last run; press {button} to update.")
        return None
    return stored


def _render_result(
    result: RetrievalResult,
    example: ExampleQuery | None,
    scenario: Scenario,
    query: str,
    doc_type: str | None,
    top_k: int,
) -> None:
    t = result.timings_ms
    parts = [f"{name} {t[key]:.0f} ms" for key, name in (("dense", "dense"), ("bm25", "BM25")) if key in t]
    rerank = f"reranking {t['rerank']:.0f} ms" if "rerank" in t else "no reranking"
    st.caption(
        f"{len(result.hits)} result(s) from {result.candidates} candidate(s) · retrieval {t['retrieval']:.0f} ms "
        f"({', '.join(parts)}) · {rerank} · total {t['total']:.0f} ms (time inside the search call; model "
        f"loading is not included). Score = {score_label(result.mode, result.reranked)}."
    )
    for note in result.notes:
        st.info(note)
    applicable, rank = rank_check(example, scenario, query, doc_type, [h.hit.doc_id for h in result.hits])
    if applicable:
        verdict = f"rank {rank}" if rank else f"not in the top {top_k}"
        (st.success if rank == 1 else st.warning)(f"Expected {example.expected_doc_id}: {verdict}.")
    elif example:
        st.caption("Expected-document check not applicable (query edited or filtered out by the document type).")
    if not result.hits:
        st.info(empty_results_message(result.mode, doc_type))
        return
    st.dataframe(ranked_rows(result), hide_index=True)
    for h in result.hits:
        with st.expander(
            f"#{h.rank} · {h.score:.4f} · {h.hit.doc_id} · chunk {h.hit.chunk_index} · "
            f"chars {h.hit.char_start}–{h.hit.char_end}"
        ):
            st.code(h.hit.text, language=None)
            st.json(
                {
                    "scenario_id": h.hit.scenario_id,
                    "doc_id": h.hit.doc_id,
                    "doc_type": h.hit.doc_type,
                    "chunk_id": h.hit.chunk_id,
                    "chunk_index": h.hit.chunk_index,
                    "char_start": h.hit.char_start,
                    "char_end": h.hit.char_end,
                    "token_count": h.hit.token_count,
                    "final_score": h.score,
                    "dense_rank": h.dense_rank,
                    "cosine_similarity": h.dense_score,
                    "bm25_rank": h.bm25_rank,
                    "bm25_score": h.bm25_score,
                    "rrf_score": h.rrf_score,
                    "rerank_logit": h.rerank_score,
                }
            )


def render_semantic_search(scenario: Scenario) -> None:
    chunking = ChunkingConfig()
    st.caption(
        "Standalone retrieval (no answer generation, i.e. not RAG). Dense: BGE embeddings in a local Qdrant "
        "server. BM25: lexical scoring of the same indexed chunks. Hybrid: Reciprocal Rank Fusion of both. "
        "Optional cross-encoder reranking. Score scales differ between methods; none is a probability."
    )
    st.markdown(
        f"**Model** `{BgeEmbedder.model_name}` · **Dimensions** {BgeEmbedder.dim} · "
        f"**Chunks** {chunking.chunk_size} tokens, overlap {chunking.overlap} · **Collection** `{COLLECTION}`  \n"
        f"**Reranker** `{RERANK_MODEL}` (optional) · "
        f"**Qdrant** `{qdrant_url()}` · [Open Qdrant Dashboard]({qdrant_url()}/dashboard)"
    )

    try:
        client = get_qdrant()
        client.get_collections()
    except Exception as exc:
        st.error(
            f"Qdrant is not reachable at {qdrant_url()} ({type(exc).__name__}). Start the server as described "
            "in docs/VECTOR_SEARCH_SETUP.md, then reload this page."
        )
        return
    status = scenario_index_status(client, scenario, chunking)
    if status is None:
        return
    if status.state == "incompatible":
        st.error(f"Index configuration mismatch: {status.detail}. Nothing was changed; resolve it before indexing.")
        return
    if status.state == "indexed":
        st.success(f"Connected · {status.chunks} chunks indexed for `{scenario.name}` (up to date).")
    elif status.state == "stale":
        st.warning(f"Index for `{scenario.name}` is out of date ({status.detail}). Reindex before searching.")
    else:
        st.warning(f"Connected · `{scenario.name}` is not indexed yet ({status.detail or 'no chunks'}).")

    cached = is_model_cached()
    allow_download = cached or st.checkbox(
        f"Allow one-time model download (~65 MB) into {default_cache_dir()}", value=False
    )
    if not cached:
        st.info("The embedding model is not in the local cache. Indexing and dense/hybrid search need it.")

    if st.button(f"Index / reindex `{scenario.name}`", disabled=not allow_download):
        try:
            report = index_scenario(client, get_embedder(), scenario, chunking)
        except Exception as exc:
            st.error(f"Indexing failed: {type(exc).__name__}: {exc}")
        else:
            st.success(
                f"Indexed {report.documents} documents → {report.chunks} chunks in {report.seconds:.2f} s "
                f"(points {report.points_before} → {report.points_after})."
            )
            for key in (RESULTS_KEY, COMPARE_KEY):  # results from the previous index are no longer valid
                st.session_state.pop(key, None)
            status = scenario_index_status(client, scenario, chunking)
            if status is None:
                return

    examples = examples_for(scenario.name)
    labels = ["(custom query)"] + [e.query for e in examples]
    choice = st.selectbox("Example query", labels, key=f"example_{scenario.name}")
    example = next((e for e in examples if e.query == choice), None)
    query = st.text_input("Query", value=example.query if example else "", key=f"query_{scenario.name}_{choice}")
    mode = MODE_LABELS[st.radio("Retrieval method", list(MODE_LABELS), horizontal=True, key=f"mode_{scenario.name}")]
    rerank = st.checkbox("Rerank the candidates with the cross-encoder", key=f"rerank_{scenario.name}")
    c1, c2, c3, c4 = st.columns(4)
    top_k = int(c1.number_input("Final top-k", min_value=1, max_value=20, value=5, step=1))
    candidates = int(
        c2.number_input("Candidate depth", min_value=1, max_value=MAX_TOP_K, value=DEFAULT_CANDIDATES, step=1)
    )
    rrf_k = int(c3.number_input("RRF constant k (hybrid)", min_value=1, max_value=1000, value=DEFAULT_RRF_K, step=1))
    doc_types = sorted({d.doc_type for d in scenario.documents if d.doc_type})
    choice_type = c4.selectbox("Document type", ["(all)"] + doc_types)
    doc_type = None if choice_type == "(all)" else choice_type
    reranker_cached = is_reranker_cached()
    allow_rerank = reranker_cached or st.checkbox(
        f"Allow one-time reranker download (~{RERANK_DOWNLOAD_MB} MB) into {default_cache_dir()}", value=False
    )
    if example:
        st.caption(f"Expected source: **{example.expected_doc_id}**. {example.note}")
    compare_params = {
        "scenario": scenario.name,
        "query": query.strip(),
        "top_k": top_k,
        "candidates": candidates,
        "rrf_k": rrf_k,
        "doc_type": doc_type,
    }
    params = compare_params | {"mode": mode, "rerank": rerank}

    can_search = (allow_download or mode == "bm25") and (allow_rerank or not rerank)
    if st.button("Search", type="primary", disabled=not can_search):
        problem = _request_problem(params, status)
        if problem:
            st.warning(problem)
        else:
            try:
                result = retrieve(
                    client,
                    BgeEmbedder if mode == "bm25" else get_embedder(),
                    scenario,
                    query,
                    mode,
                    top_k,
                    candidates,
                    doc_type,
                    get_reranker() if rerank else None,
                    rrf_k,
                    chunking,
                )
            except Exception as exc:
                st.session_state.pop(RESULTS_KEY, None)
                st.error(f"Search failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state[RESULTS_KEY] = {**params, "result": result}

    if st.button("Compare all six configurations", disabled=not (allow_download and allow_rerank)):
        problem = _request_problem(compare_params, status)
        if problem:
            st.warning(problem)
        else:
            try:
                results = [
                    retrieve(
                        client,
                        get_embedder(),
                        scenario,
                        query,
                        m,
                        top_k,
                        candidates,
                        doc_type,
                        get_reranker() if r else None,
                        rrf_k,
                        chunking,
                    )
                    for m in MODES
                    for r in (False, True)
                ]
            except Exception as exc:
                st.session_state.pop(COMPARE_KEY, None)
                st.error(f"Comparison failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state[COMPARE_KEY] = {**compare_params, "results": results}

    stored = _stored(RESULTS_KEY, params, status, "Search")
    if stored:
        _render_result(stored["result"], example, scenario, query, doc_type, top_k)
    compared = _stored(COMPARE_KEY, compare_params, status, "Compare")
    if compared:
        applicable, _ = rank_check(example, scenario, query, doc_type, [])
        st.markdown("**Same query, all six configurations**")
        st.dataframe(
            comparison_rows(compared["results"], example.expected_doc_id if applicable else None), hide_index=True
        )
        st.caption(
            "Latencies cover retrieval and reranking inside each search call. Loading a model happens before "
            "the call and is not included; the first query after loading can still be slower (ONNX warm-up)."
        )
