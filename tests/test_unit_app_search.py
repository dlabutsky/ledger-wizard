"""Unit tests for the Semantic Search tab (streamlit, Qdrant, models and retrieval calls mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import make_context, make_documents
from ui_support import fake_streamlit, patch_ui, texts

import app
from ledger_wizard.domain import SourceDocument
from ledger_wizard.retrieval.examples import ExampleQuery
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import IndexReport, IndexStatus, SearchHit
from ledger_wizard.ui import common as common_ui
from ledger_wizard.ui import search as search_ui

pytestmark = pytest.mark.unit

MISS = "How much did the customer pay towards the consulting bill, and what is still outstanding?"


def hit(doc_id, score=0.5, chunk=0, scenario_id="a_normal"):
    return SearchHit(score, scenario_id, doc_id, "memo", chunk, 0, 12, "line one\nline two", 9)


def dense_result(*docs, mode="dense", reranked=False, timings=None):
    hits = [
        RankedHit(
            hit(d, 0.7 - i / 10),
            rank=i + 1,
            score=round(0.7 - i / 10, 2),
            dense_rank=i + 1,
            dense_score=round(0.7 - i / 10, 2),
        )
        for i, d in enumerate(docs)
    ]
    return RetrievalResult(mode, reranked, hits, len(hits), timings or {"dense": 4.0, "retrieval": 4.2, "total": 4.2})


@pytest.fixture
def ui(monkeypatch):
    st = fake_streamlit()
    col = MagicMock(name="column")
    col.selectbox.return_value = "(all)"
    st.columns.side_effect = lambda spec: [col] * (spec if isinstance(spec, int) else len(spec))
    st.selectbox.return_value = "(custom query)"
    st.text_input.return_value = "bank payment"
    st.radio.return_value = "Dense"
    patch_ui(monkeypatch, st=st)
    client = MagicMock(name="qdrant")
    env = SimpleNamespace(
        st=st,
        col=col,
        client=client,
        statuses=[IndexStatus("indexed", 5)],
        retrieved=[],
        indexed=[],
        result=dense_result("D003", "D004"),
        clicks={},
        boxes={},
        numbers={"Final top-k": 3, "Candidate depth": 10, "RRF constant k (hybrid)": 60},
        embedder_loads=0,
    )

    def button(label, **kw):
        name = "index" if label.startswith("Index") else "compare" if label.startswith("Compare") else "search"
        return env.clicks.get(name, False)

    st.button.side_effect = button
    # boxes: "Rerank" (the rerank option), "model" / "reranker" (the one-time download permissions)
    st.checkbox.side_effect = lambda label, **kw: env.boxes.get(
        label.split()[0] if label.startswith("Rerank") else label.split()[2], False
    )
    col.number_input.side_effect = lambda label, **kw: env.numbers[label]

    def status(c, e, sc, ch):
        value = env.statuses.pop(0) if len(env.statuses) > 1 else env.statuses[0]
        if isinstance(value, Exception):
            raise value
        return value

    def fake_retrieve(c, e, sc, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking):
        env.retrieved.append(
            (e, sc.name, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking.chunk_size)
        )
        if isinstance(env.result, Exception):
            raise env.result
        return env.result

    def fake_index(c, e, sc, chunking):
        env.indexed.append((e, sc.name, chunking.chunk_size))
        if isinstance(env.index_result, Exception):
            raise env.index_result
        return env.index_result

    def load_embedder():
        env.embedder_loads += 1
        return "EMBEDDER"

    env.index_result = IndexReport("a_normal", 5, 5, [], 0, 5, 0.42)
    patch_ui(monkeypatch, get_qdrant=lambda: client)
    patch_ui(monkeypatch, get_embedder=load_embedder)
    patch_ui(monkeypatch, get_reranker=lambda: "RERANKER")
    patch_ui(monkeypatch, is_model_cached=lambda: True)
    patch_ui(monkeypatch, is_reranker_cached=lambda: True)
    patch_ui(monkeypatch, index_status=status)
    patch_ui(monkeypatch, retrieve=fake_retrieve)
    patch_ui(monkeypatch, index_scenario=fake_index)
    return env


def make_scenario(name="a_normal"):
    docs = make_documents() + [
        SourceDocument(
            doc_id="D004",
            filename="D004.txt",
            doc_type="remittance_advice",
            title="Remittance",
            text="EUR 1,200.00 partial payment",
        )
    ]
    return SimpleNamespace(name=name, title="A", description="", context=make_context(), documents=docs)


@pytest.fixture
def scenario():
    return make_scenario()


def press(ui, scenario, button="search"):
    ui.clicks = {button: True}
    app.render_semantic_search(scenario)
    ui.clicks = {}


def disabled(ui):
    return {c.args[0].split()[0]: c.kwargs["disabled"] for c in ui.st.button.call_args_list}


# ------------------------------------------------------------------ status and setup


def test_shows_models_collection_retrieval_kind_and_dashboard_link(ui, scenario, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:7333")
    app.render_semantic_search(scenario)
    info = texts(ui.st.markdown)
    for part in (
        "**Model** `BAAI/bge-small-en-v1.5`",
        "**Dimensions** 384",
        "**Chunks** 256 tokens, overlap 32",
        "**Collection** `ledgerwizard_documents`",
        "**Reranker** `Xenova/ms-marco-MiniLM-L-6-v2` (optional)",
        "[Open Qdrant Dashboard](http://127.0.0.1:7333/dashboard)",
    ):
        assert part in info
    caption = texts(ui.st.caption)
    assert "not RAG" in caption and "Reciprocal Rank Fusion" in caption and "none is a probability" in caption
    assert "5 chunks indexed for `a_normal` (up to date)" in texts(ui.st.success)
    assert ui.st.radio.call_args.args[:2] == ("Retrieval method", ["Dense", "BM25", "Hybrid"])


@pytest.mark.parametrize("failure", ["connect", "ping"])
def test_unreachable_qdrant(ui, scenario, monkeypatch, failure):
    if failure == "connect":
        patch_ui(monkeypatch, get_qdrant=MagicMock(side_effect=ConnectionError("refused")))
    else:
        ui.client.get_collections.side_effect = OSError("refused")
    app.render_semantic_search(scenario)
    assert "Qdrant is not reachable" in texts(ui.st.error)
    ui.st.button.assert_not_called()


def test_status_error_on_first_render_is_reported(ui, scenario):
    ui.statuses = [RuntimeError("scroll timed out")]
    app.render_semantic_search(scenario)
    assert "Could not read the index status: RuntimeError: scroll timed out" in texts(ui.st.error)
    ui.st.button.assert_not_called()


def test_status_error_after_indexing_is_reported(ui, scenario):
    ui.statuses = [IndexStatus("not_indexed", 0), RuntimeError("server went away")]
    press(ui, scenario, "index")
    assert "Indexed 5 documents" in texts(ui.st.success)
    assert "Could not read the index status: RuntimeError: server went away" in texts(ui.st.error)
    ui.st.selectbox.assert_not_called()


def test_incompatible_collection_blocks_indexing(ui, scenario):
    ui.statuses = [IndexStatus("incompatible", 0, "built with other-model")]
    app.render_semantic_search(scenario)
    assert "Index configuration mismatch: built with other-model" in texts(ui.st.error)
    ui.st.button.assert_not_called()


@pytest.mark.parametrize(
    "status, shown",
    [
        (IndexStatus("not_indexed", 0), "is not indexed yet (no chunks)"),
        (IndexStatus("no_collection", 0, "collection 'x' does not exist yet"), "does not exist yet"),
        (IndexStatus("stale", 5, "changed: D001"), "out of date (changed: D001). Reindex before searching."),
    ],
)
def test_unindexed_and_stale_states_warn(ui, scenario, status, shown):
    ui.statuses = [status]
    app.render_semantic_search(scenario)
    assert shown in texts(ui.st.warning)


# ---------------------------------------------------------- explicit model downloads


def test_cached_models_need_no_permission(ui, scenario):
    app.render_semantic_search(scenario)
    assert [c.args[0] for c in ui.st.checkbox.call_args_list] == ["Rerank the candidates with the cross-encoder"]
    assert disabled(ui) == {"Index": False, "Search": False, "Compare": False}


@pytest.mark.parametrize("method, search_disabled", [("Dense", True), ("Hybrid", True), ("BM25", False)])
def test_missing_embedding_model_blocks_only_what_needs_it(ui, scenario, monkeypatch, method, search_disabled):
    patch_ui(monkeypatch, is_model_cached=lambda: False)
    ui.st.radio.return_value = method
    app.render_semantic_search(scenario)
    assert "not in the local cache" in texts(ui.st.info)
    assert "Allow one-time model download (~65 MB)" in texts(ui.st.checkbox)
    assert disabled(ui) == {"Index": True, "Search": search_disabled, "Compare": True}


@pytest.mark.parametrize(
    "rerank, allowed, search_disabled, compare_disabled",
    [(True, False, True, True), (True, True, False, False), (False, False, False, True)],
)
def test_missing_reranker_requires_explicit_download_permission(
    ui, scenario, monkeypatch, rerank, allowed, search_disabled, compare_disabled
):
    patch_ui(monkeypatch, is_reranker_cached=lambda: False)
    ui.boxes = {"Rerank": rerank, "reranker": allowed}
    app.render_semantic_search(scenario)
    assert "Allow one-time reranker download (~91 MB)" in texts(ui.st.checkbox)
    assert disabled(ui) == {"Index": False, "Search": search_disabled, "Compare": compare_disabled}


# ------------------------------------------------------------------------- indexing


def test_index_button_indexes_and_invalidates_previous_results(ui, scenario):
    press(ui, scenario)
    press(ui, scenario, "compare")
    assert {search_ui.RESULTS_KEY, search_ui.COMPARE_KEY} <= set(ui.st.session_state)
    ui.statuses = [IndexStatus("stale", 5, "changed: D001"), IndexStatus("indexed", 5)]
    press(ui, scenario, "index")
    assert ui.indexed == [("EMBEDDER", "a_normal", 256)]
    assert "Indexed 5 documents → 5 chunks in 0.42 s (points 0 → 5)" in texts(ui.st.success)
    assert search_ui.RESULTS_KEY not in ui.st.session_state and search_ui.COMPARE_KEY not in ui.st.session_state


def test_index_failure_is_reported(ui, scenario):
    ui.index_result = RuntimeError("disk full")
    press(ui, scenario, "index")
    assert "Indexing failed: RuntimeError: disk full" in texts(ui.st.error)


# -------------------------------------------------------------------------- search


def test_dense_search_shows_ranks_scores_latency_and_metadata(ui, scenario):
    press(ui, scenario)
    assert ui.retrieved == [("EMBEDDER", "a_normal", "bank payment", "dense", 3, 10, None, None, 60, 256)]
    (rows,), _ = ui.st.dataframe.call_args
    assert rows[0] == {
        "Rank": 1,
        "Document": "D003",
        "Type": "memo",
        "Chunk": 0,
        "Chars": "0–12",
        "Score": 0.7,
        "Dense rank": 1,
        "Cosine": 0.7,
        "Text": "line one line two",
    }
    assert "#1 · 0.7000 · D003 · chunk 0 · chars 0–12" in texts(ui.st.expander)
    assert ui.st.code.call_args_list[0].args[0] == "line one\nline two"
    details = ui.st.json.call_args_list[1].args[0]
    assert details["cosine_similarity"] == 0.6 and details["bm25_rank"] is None
    assert details["chunk_id"] == hit("D004").chunk_id
    caption = texts(ui.st.caption)
    assert "2 result(s) from 2 candidate(s) · retrieval 4 ms (dense 4 ms) · no reranking · total 4 ms" in caption
    assert "model loading is not included" in caption
    assert "Score = cosine similarity" in caption


def test_bm25_search_loads_no_embedding_model(ui, scenario):
    ui.st.radio.return_value = "BM25"
    ui.result = RetrievalResult(
        "bm25",
        False,
        [RankedHit(hit("D004", 2.5), 1, 2.5, bm25_rank=1, bm25_score=2.5)],
        1,
        {"bm25": 1.5, "retrieval": 1.6, "total": 1.6},
    )
    press(ui, scenario)
    assert ui.retrieved[0][0] is common_ui.BgeEmbedder and ui.retrieved[0][3] == "bm25" and ui.embedder_loads == 0
    (rows,), _ = ui.st.dataframe.call_args
    assert rows[0]["BM25 rank"] == 1 and rows[0]["BM25"] == 2.5 and "Cosine" not in rows[0]
    assert "retrieval 2 ms (BM25 2 ms)" in texts(ui.st.caption) and "Score = BM25 score" in texts(ui.st.caption)


def test_hybrid_search_with_reranking_shows_every_component(ui, scenario):
    ui.st.radio.return_value = "Hybrid"
    ui.boxes = {"Rerank": True}
    ui.numbers["RRF constant k (hybrid)"] = 10
    ui.result = RetrievalResult(
        "hybrid",
        True,
        [
            RankedHit(
                hit("D004"),
                1,
                2.1,
                dense_rank=3,
                dense_score=0.57,
                bm25_rank=None,
                bm25_score=None,
                rrf_score=0.0769,
                rerank_score=2.1,
            )
        ],
        8,
        {"dense": 9.0, "bm25": 1.0, "retrieval": 10.3, "rerank": 150.4, "total": 160.7},
    )
    press(ui, scenario)
    assert ui.retrieved[0][3] == "hybrid" and ui.retrieved[0][7] == "RERANKER" and ui.retrieved[0][8] == 10
    (rows,), _ = ui.st.dataframe.call_args
    assert {k: rows[0][k] for k in ("Dense rank", "Cosine", "BM25 rank", "BM25", "RRF", "Rerank logit")} == {
        "Dense rank": 3,
        "Cosine": 0.57,
        "BM25 rank": None,
        "BM25": None,
        "RRF": 0.0769,
        "Rerank logit": 2.1,
    }
    caption = texts(ui.st.caption)
    assert "1 result(s) from 8 candidate(s) · retrieval 10 ms (dense 9 ms, BM25 1 ms) · reranking 150 ms" in caption
    assert "cross-encoder logit" in caption and "not a probability" in caption


@pytest.mark.parametrize(
    "mode, doc_type, message",
    [
        ("bm25", "(all)", "BM25 found no chunk in this scenario that shares a search term with the query."),
        ("bm25", "bank_statement", "BM25 found no chunk among `bank_statement` documents that shares a search term"),
        ("dense", "bank_statement", "there is no indexed chunk among `bank_statement` documents."),
        ("hybrid", "(all)", "there is no indexed chunk in this scenario."),
    ],
)
def test_empty_result_is_explained_for_the_method_and_filter(ui, scenario, mode, doc_type, message):
    """Regression: the empty-results text always blamed BM25, even for dense search with a filter."""
    ui.st.radio.return_value = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid"}[mode]
    ui.col.selectbox.return_value = doc_type
    ui.result = RetrievalResult(mode, False, [], 0, {"retrieval": 1.0, "total": 1.0})
    press(ui, scenario)
    assert message in texts(ui.st.info)
    ui.st.dataframe.assert_not_called()


def test_retrieval_notes_are_shown(ui, scenario):
    ui.st.radio.return_value = "Hybrid"
    ui.result = RetrievalResult(
        "hybrid",
        False,
        dense_result("D003").hits,
        1,
        {"retrieval": 1.0, "total": 1.0},
        notes=["BM25 skipped: the query has no searchable terms"],
    )
    press(ui, scenario)
    assert "BM25 skipped: the query has no searchable terms" in texts(ui.st.info)
    ui.st.dataframe.assert_called_once()


def test_results_persist_across_reruns_with_same_parameters(ui, scenario):
    press(ui, scenario)
    ui.st.dataframe.reset_mock()
    app.render_semantic_search(scenario)  # e.g. rerun after expanding a result
    assert len(ui.retrieved) == 1 and ui.st.dataframe.call_count == 1


@pytest.mark.parametrize("change", ["query", "top_k", "doc_type", "mode", "rerank", "candidates", "rrf_k"])
def test_results_hidden_when_parameters_change(ui, scenario, change):
    press(ui, scenario)
    ui.st.dataframe.reset_mock()
    if change == "query":
        ui.st.text_input.return_value = "something else"
    elif change == "top_k":
        ui.numbers["Final top-k"] = 4
    elif change == "doc_type":
        ui.col.selectbox.return_value = "bank_statement"
    elif change == "mode":
        ui.st.radio.return_value = "Hybrid"
    elif change == "rerank":
        ui.boxes = {"Rerank": True}
    elif change == "candidates":
        ui.numbers["Candidate depth"] = 20
    else:
        ui.numbers["RRF constant k (hybrid)"] = 30
    app.render_semantic_search(scenario)
    ui.st.dataframe.assert_not_called()
    assert "press Search to update" in texts(ui.st.caption)


def test_results_never_shown_for_another_scenario(ui, scenario):
    press(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.st.caption.reset_mock()
    app.render_semantic_search(make_scenario("b_duplicate"))
    ui.st.dataframe.assert_not_called()
    assert "press Search" not in texts(ui.st.caption)


def test_stored_results_hidden_when_index_becomes_stale(ui, scenario):
    press(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.statuses = [IndexStatus("stale", 5, "changed: D002")]
    app.render_semantic_search(scenario)
    ui.st.dataframe.assert_not_called()


def test_search_with_doc_type_filter(ui, scenario):
    ui.col.selectbox.return_value = "bank_statement"
    press(ui, scenario)
    assert ui.retrieved[0][6] == "bank_statement"
    assert ui.col.selectbox.call_args.args[1] == [
        "(all)",
        "bank_statement",
        "payment_confirmation",
        "remittance_advice",
        "supplier_invoice",
    ]


@pytest.mark.parametrize(
    "docs, element, verdict",
    [
        (["D004"], "success", "Expected D004: rank 1."),
        (["D002", "D001", "D004"], "warning", "Expected D004: rank 3."),
        (["D002"], "warning", "Expected D004: not in the top 3."),
    ],
)
def test_example_query_reports_rank_of_expected_document(ui, scenario, docs, element, verdict):
    ui.st.selectbox.return_value = MISS
    ui.st.text_input.return_value = MISS
    ui.result = dense_result(*docs)
    press(ui, scenario)
    labels = ui.st.selectbox.call_args.args[1]
    assert labels[0] == "(custom query)" and MISS in labels and len(labels) == 4
    assert ui.st.text_input.call_args.kwargs["value"] == MISS
    assert "Expected source: **D004**. Known miss" in texts(ui.st.caption)
    assert verdict in texts(getattr(ui.st, element))


@pytest.mark.parametrize("query, doc_type", [(MISS + " Please.", "(all)"), (MISS, "bank_statement")])
def test_rank_check_not_applied_to_edited_query_or_excluding_filter(ui, scenario, query, doc_type):
    ui.st.selectbox.return_value = MISS
    ui.st.text_input.return_value = query
    ui.col.selectbox.return_value = doc_type
    press(ui, scenario)
    assert "Expected D004" not in texts(ui.st.success) + texts(ui.st.warning)
    assert "check not applicable" in texts(ui.st.caption)


def test_custom_query_starts_empty(ui, scenario):
    app.render_semantic_search(scenario)
    assert ui.st.text_input.call_args.kwargs["value"] == ""
    assert "Expected source" not in texts(ui.st.caption)


@pytest.mark.parametrize("button", ["search", "compare"])
def test_invalid_requests_are_not_run(ui, scenario, button):
    ui.st.text_input.return_value = "   "
    press(ui, scenario, button)
    assert "Enter a query." in texts(ui.st.warning)

    ui.st.text_input.return_value = "bank"
    ui.statuses = [IndexStatus("stale", 5, "changed: D001")]
    press(ui, scenario, button)
    assert "Index (or reindex) this scenario first." in texts(ui.st.warning)

    ui.statuses = [IndexStatus("indexed", 5)]
    ui.numbers |= {"Final top-k": 5, "Candidate depth": 4}
    press(ui, scenario, button)
    assert "Candidate depth must be at least the final top-k." in texts(ui.st.warning)
    assert ui.retrieved == []


def test_search_failure_is_reported_and_clears_old_results(ui, scenario):
    press(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.result = ValueError("query of 600 tokens exceeds the 512-token limit")
    press(ui, scenario)
    assert "Search failed: ValueError: query of 600 tokens" in texts(ui.st.error)
    assert search_ui.RESULTS_KEY not in ui.st.session_state
    ui.st.dataframe.assert_not_called()


# ---------------------------------------------------------------------- comparison


def test_compare_runs_all_six_configurations_for_the_same_query(ui, scenario):
    ui.st.selectbox.return_value = MISS
    ui.st.text_input.return_value = MISS
    ui.result = dense_result("D002", "D004")
    press(ui, scenario, "compare")
    assert [(r[3], r[7]) for r in ui.retrieved] == [
        ("dense", None),
        ("dense", "RERANKER"),
        ("bm25", None),
        ("bm25", "RERANKER"),
        ("hybrid", None),
        ("hybrid", "RERANKER"),
    ]
    assert {r[0] for r in ui.retrieved} == {"EMBEDDER"}
    (rows,), _ = ui.st.dataframe.call_args
    assert len(rows) == 6 and rows[0]["Rank of D004"] == 2
    assert "**Same query, all six configurations**" in texts(ui.st.markdown)
    caption = texts(ui.st.caption)  # regression: latency is measured inside the search call only
    assert "Loading a model happens before the call and is not included" in caption
    assert "first run includes model loading" not in caption


def test_comparison_is_kept_for_the_same_query_but_not_for_another(ui, scenario):
    press(ui, scenario, "compare")
    ui.st.radio.return_value = "Hybrid"  # the method choice does not affect the comparison
    ui.st.dataframe.reset_mock()
    app.render_semantic_search(scenario)
    assert ui.st.dataframe.call_count == 1 and len(ui.retrieved) == 6
    ui.st.text_input.return_value = "another query"
    ui.st.dataframe.reset_mock()
    app.render_semantic_search(scenario)
    ui.st.dataframe.assert_not_called()
    assert "press Compare to update" in texts(ui.st.caption)


def test_comparison_failure_is_reported_and_clears_old_comparison(ui, scenario):
    press(ui, scenario, "compare")
    ui.result = RuntimeError("model crashed")
    press(ui, scenario, "compare")
    assert "Comparison failed: RuntimeError: model crashed" in texts(ui.st.error)
    assert search_ui.COMPARE_KEY not in ui.st.session_state


# ---------------------------------------------------------------------- pure helpers


def test_rank_check():
    sc = make_scenario()
    ex = ExampleQuery("a_normal", "q", "D004")
    docs = ["D001", "D004"]
    assert search_ui.rank_check(None, sc, "q", None, docs) == (False, None)
    assert search_ui.rank_check(ex, sc, " q ", None, docs) == (True, 2)
    assert search_ui.rank_check(ex, sc, "q", "remittance_advice", docs[1:]) == (True, 1)
    assert search_ui.rank_check(ex, sc, "q", "memo", docs) == (False, None)
    assert search_ui.rank_check(ex, sc, "q2", None, docs) == (False, None)
    assert search_ui.rank_check(ex, sc, "q", None, []) == (True, None)


@pytest.mark.parametrize(
    "mode, reranked, expected",
    [
        ("dense", False, "cosine similarity"),
        ("bm25", False, "BM25 score"),
        ("hybrid", False, "RRF score"),
        ("bm25", True, "cross-encoder logit"),
    ],
)
def test_score_label(mode, reranked, expected):
    assert search_ui.score_label(mode, reranked).startswith(expected)


def test_ranked_rows_show_only_applicable_columns():
    dense = search_ui.ranked_rows(dense_result("D1"))[0]
    assert "BM25" not in dense and "RRF" not in dense and "Rerank logit" not in dense
    hybrid = search_ui.ranked_rows(
        RetrievalResult(
            "hybrid", False, [RankedHit(hit("D1"), 1, 0.03, bm25_rank=1, bm25_score=1.23456, rrf_score=0.0164)], 1
        )
    )[0]
    assert (hybrid["Dense rank"], hybrid["Cosine"], hybrid["BM25"], hybrid["RRF"]) == (None, None, 1.235, 0.0164)


def test_table_columns_keep_one_type_for_streamlit_arrow():
    """Regression: '' or '—' placeholders in numeric columns made Streamlit log Arrow conversion tracebacks."""
    import pandas as pd
    import pyarrow as pa

    hybrid = RetrievalResult(
        "hybrid",
        True,
        [
            RankedHit(hit("D1"), 1, 2.0, dense_rank=1, dense_score=0.6, rrf_score=0.016, rerank_score=2.0),
            RankedHit(hit("D2"), 2, 1.0, bm25_rank=1, bm25_score=1.5, rrf_score=0.016, rerank_score=1.0),
        ],
        2,
        {"retrieval": 1.0, "rerank": 1.0, "total": 2.0},
    )
    pa.Table.from_pandas(pd.DataFrame(search_ui.ranked_rows(hybrid)))
    pa.Table.from_pandas(pd.DataFrame(search_ui.comparison_rows([dense_result("D1"), dense_result("D2")], "D2")))


def test_comparison_rows_with_and_without_expected_document():
    results = [
        dense_result("D1", "D2"),
        RetrievalResult("bm25", True, [], 0, {"retrieval": 1.0, "rerank": 0.0, "total": 1.0}),
    ]
    rows = search_ui.comparison_rows(results, "D2")
    assert rows[0] == {
        "Method": "Dense",
        "Rerank": "no",
        "Results (best first)": "D1 › D2",
        "Rank of D2": 2,
        "Retrieval ms": 4.2,
        "Rerank ms": 0.0,
        "Total ms": 4.2,
    }
    assert rows[1]["Method"] == "BM25" and rows[1]["Rerank"] == "yes" and rows[1]["Results (best first)"] == "(none)"
    assert rows[1]["Rank of D2"] is None
    assert "Rank of D2" not in search_ui.comparison_rows(results, None)[0]


def test_cached_resources_wrap_models_and_client(monkeypatch):
    patch_ui(monkeypatch, BgeEmbedder=lambda: "bge")
    patch_ui(monkeypatch, CrossEncoderReranker=lambda: "cross-encoder")
    patch_ui(monkeypatch, connect=lambda: "client")
    for f in (common_ui.get_embedder, common_ui.get_reranker, common_ui.get_qdrant):
        f.clear()
    assert (common_ui.get_embedder(), common_ui.get_reranker(), common_ui.get_qdrant()) == (
        "bge",
        "cross-encoder",
        "client",
    )
    for f in (common_ui.get_embedder, common_ui.get_reranker, common_ui.get_qdrant):
        f.clear()


def test_qdrant_url_default(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert common_ui.qdrant_url() == "http://127.0.0.1:6333"
