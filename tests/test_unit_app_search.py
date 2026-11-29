"""Unit tests for the Semantic Search tab (streamlit, Qdrant, model and retrieval calls mocked)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import make_context, make_documents
from test_unit_app import fake_streamlit, texts

import app
from ledger_wizard.domain import SourceDocument
from ledger_wizard.retrieval.examples import ExampleQuery
from ledger_wizard.retrieval.store import IndexReport, IndexStatus, SearchHit

pytestmark = pytest.mark.unit

MISS = "How much did the customer pay towards the consulting bill, and what is still outstanding?"


def hit(doc_id, score, chunk=0, scenario_id="a_normal"):
    return SearchHit(score, scenario_id, doc_id, "memo", chunk, 0, 12, "line one\nline two", 9)


@pytest.fixture
def ui(monkeypatch):
    st = fake_streamlit()
    col = MagicMock(name="column")
    col.number_input.return_value = 3
    col.selectbox.return_value = "(all)"
    st.columns.side_effect = lambda spec: [col] * (spec if isinstance(spec, int) else len(spec))
    st.button.side_effect = lambda label, **kw: env.clicks.get("index" if label.startswith("Index") else "search", False)
    st.selectbox.return_value = "(custom query)"
    st.text_input.return_value = "bank payment"
    st.checkbox.return_value = False
    monkeypatch.setattr(app, "st", st)
    client = MagicMock(name="qdrant")
    env = SimpleNamespace(st=st, col=col, client=client, statuses=[IndexStatus("indexed", 5)], searched=[], indexed=[],
                          hits=[hit("D003", 0.71), hit("D004", 0.65)], clicks={})

    def status(c, e, sc, ch):
        value = env.statuses.pop(0) if len(env.statuses) > 1 else env.statuses[0]
        if isinstance(value, Exception):
            raise value
        return value

    def fake_search(c, e, sc, query, top_k, doc_type, chunking):
        env.searched.append((e, sc.name, query, top_k, doc_type, chunking.chunk_size))
        if isinstance(env.hits, Exception):
            raise env.hits
        return env.hits

    def fake_index(c, e, sc, chunking):
        env.indexed.append((e, sc.name, chunking.chunk_size))
        if isinstance(env.index_result, Exception):
            raise env.index_result
        return env.index_result

    env.index_result = IndexReport("a_normal", 5, 5, [], 0, 5, 0.42)
    monkeypatch.setattr(app, "get_qdrant", lambda: client)
    monkeypatch.setattr(app, "get_embedder", lambda: "EMBEDDER")
    monkeypatch.setattr(app, "is_model_cached", lambda: True)
    monkeypatch.setattr(app, "index_status", status)
    monkeypatch.setattr(app, "search_documents", fake_search)
    monkeypatch.setattr(app, "index_scenario", fake_index)
    return env


def make_scenario(name="a_normal"):
    docs = make_documents() + [SourceDocument(doc_id="D004", filename="D004.txt", doc_type="remittance_advice",
                                              title="Remittance", text="EUR 1,200.00 partial payment")]
    return SimpleNamespace(name=name, title="A", description="", context=make_context(), documents=docs)


@pytest.fixture
def scenario():
    return make_scenario()


def search(ui, scenario, **clicks):
    ui.clicks = {"search": True} | clicks
    app.render_semantic_search(scenario)
    ui.clicks = {}


# ------------------------------------------------------------------ status and setup


def test_shows_model_collection_retrieval_kind_and_dashboard_link(ui, scenario, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:7333")
    app.render_semantic_search(scenario)
    info = texts(ui.st.markdown)
    for part in ("**Model** `BAAI/bge-small-en-v1.5`", "**Dimensions** 384", "**Chunks** 256 tokens, overlap 32",
                 "**Collection** `ledgerwizard_documents`", "[Open Qdrant Dashboard](http://127.0.0.1:7333/dashboard)"):
        assert part in info
    assert "not RAG" in texts(ui.st.caption)
    assert "5 chunks indexed for `a_normal` (up to date)" in texts(ui.st.success)


@pytest.mark.parametrize("failure", ["connect", "ping"])
def test_unreachable_qdrant(ui, scenario, monkeypatch, failure):
    if failure == "connect":
        monkeypatch.setattr(app, "get_qdrant", MagicMock(side_effect=ConnectionError("refused")))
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
    ui.clicks = {"index": True}
    app.render_semantic_search(scenario)
    assert "Indexed 5 documents" in texts(ui.st.success)
    assert "Could not read the index status: RuntimeError: server went away" in texts(ui.st.error)
    ui.st.selectbox.assert_not_called()


def test_incompatible_collection_blocks_indexing(ui, scenario):
    ui.statuses = [IndexStatus("incompatible", 0, "built with other-model")]
    app.render_semantic_search(scenario)
    assert "Index configuration mismatch: built with other-model" in texts(ui.st.error)
    ui.st.button.assert_not_called()


@pytest.mark.parametrize("status, shown", [
    (IndexStatus("not_indexed", 0), "is not indexed yet (no chunks)"),
    (IndexStatus("no_collection", 0, "collection 'x' does not exist yet"), "does not exist yet"),
    (IndexStatus("stale", 5, "changed: D001"), "out of date (changed: D001). Reindex before searching."),
])
def test_unindexed_and_stale_states_warn(ui, scenario, status, shown):
    ui.statuses = [status]
    app.render_semantic_search(scenario)
    assert shown in texts(ui.st.warning)


def test_missing_model_requires_explicit_download_permission(ui, scenario, monkeypatch):
    monkeypatch.setattr(app, "is_model_cached", lambda: False)
    app.render_semantic_search(scenario)
    assert "not in the local cache" in texts(ui.st.info)
    assert "Allow one-time model download" in texts(ui.st.checkbox)
    assert [c.kwargs["disabled"] for c in ui.st.button.call_args_list] == [True, True]


def test_cached_model_needs_no_permission(ui, scenario):
    app.render_semantic_search(scenario)
    ui.st.checkbox.assert_not_called()
    assert [c.kwargs["disabled"] for c in ui.st.button.call_args_list] == [False, False]


# ------------------------------------------------------------------------- indexing


def test_index_button_indexes_and_invalidates_previous_results(ui, scenario):
    search(ui, scenario)
    assert app.RESULTS_KEY in ui.st.session_state
    ui.statuses = [IndexStatus("stale", 5, "changed: D001"), IndexStatus("indexed", 5)]
    ui.clicks = {"index": True}
    app.render_semantic_search(scenario)
    assert ui.indexed == [("EMBEDDER", "a_normal", 256)]
    assert "Indexed 5 documents → 5 chunks in 0.42 s (points 0 → 5)" in texts(ui.st.success)
    assert app.RESULTS_KEY not in ui.st.session_state


def test_index_failure_is_reported(ui, scenario):
    ui.index_result = RuntimeError("disk full")
    ui.clicks = {"index": True}
    app.render_semantic_search(scenario)
    assert "Indexing failed: RuntimeError: disk full" in texts(ui.st.error)


# -------------------------------------------------------------------------- search


def test_search_shows_ranked_real_scores_and_metadata(ui, scenario):
    search(ui, scenario)
    assert ui.searched == [("EMBEDDER", "a_normal", "bank payment", 3, None, 256)]
    (rows,), _ = ui.st.dataframe.call_args
    assert rows[0] == {"Rank": 1, "Cosine similarity": 0.71, "Document": "D003", "Type": "memo", "Chunk": 0,
                       "Chars": "0–12", "Tokens": 9, "Text": "line one line two"}
    assert "#1 · 0.7100 · D003 · chunk 0 · chars 0–12" in texts(ui.st.expander)
    assert ui.st.code.call_args_list[0].args[0] == "line one\nline two"
    assert ui.st.json.call_args_list[1].args[0]["cosine_similarity"] == 0.65
    assert "2 result(s) in" in texts(ui.st.caption)


def test_results_persist_across_reruns_with_same_parameters(ui, scenario):
    search(ui, scenario)
    ui.st.dataframe.reset_mock()
    app.render_semantic_search(scenario)  # e.g. rerun after expanding a result
    assert len(ui.searched) == 1 and ui.st.dataframe.call_count == 1


@pytest.mark.parametrize("change", ["query", "top_k", "doc_type"])
def test_results_hidden_when_parameters_change(ui, scenario, change):
    search(ui, scenario)
    ui.st.dataframe.reset_mock()
    if change == "query":
        ui.st.text_input.return_value = "something else"
    elif change == "top_k":
        ui.col.number_input.return_value = 4
    else:
        ui.col.selectbox.return_value = "bank_statement"
    app.render_semantic_search(scenario)
    ui.st.dataframe.assert_not_called()
    assert "press Search to update" in texts(ui.st.caption)


def test_results_never_shown_for_another_scenario(ui, scenario):
    search(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.st.caption.reset_mock()
    app.render_semantic_search(make_scenario("b_duplicate"))
    ui.st.dataframe.assert_not_called()
    assert "press Search" not in texts(ui.st.caption)


def test_stored_results_hidden_when_index_becomes_stale(ui, scenario):
    search(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.statuses = [IndexStatus("stale", 5, "changed: D002")]
    app.render_semantic_search(scenario)
    ui.st.dataframe.assert_not_called()


def test_search_with_doc_type_filter(ui, scenario):
    ui.col.selectbox.return_value = "bank_statement"
    search(ui, scenario)
    assert ui.searched[0][4] == "bank_statement"
    assert ui.col.selectbox.call_args.args[1] == ["(all)", "bank_statement", "payment_confirmation",
                                                  "remittance_advice", "supplier_invoice"]


@pytest.mark.parametrize("hits, element, verdict", [
    ([hit("D004", 0.7)], "success", "Expected D004: rank 1."),
    ([hit("D002", 0.61), hit("D001", 0.59), hit("D004", 0.57)], "warning", "Expected D004: rank 3."),
    ([hit("D002", 0.61)], "warning", "Expected D004: not in the top 3."),
])
def test_example_query_reports_rank_of_expected_document(ui, scenario, hits, element, verdict):
    ui.st.selectbox.return_value = MISS
    ui.st.text_input.return_value = MISS
    ui.hits = hits
    search(ui, scenario)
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
    search(ui, scenario)
    assert "Expected D004" not in texts(ui.st.success) + texts(ui.st.warning)
    assert "check not applicable" in texts(ui.st.caption)


def test_custom_query_starts_empty(ui, scenario):
    app.render_semantic_search(scenario)
    assert ui.st.text_input.call_args.kwargs["value"] == ""
    assert "Expected source" not in texts(ui.st.caption)


def test_empty_query_and_unindexed_scenario_are_not_searched(ui, scenario):
    ui.st.text_input.return_value = "   "
    search(ui, scenario)
    assert "Enter a query." in texts(ui.st.warning) and ui.searched == []

    ui.st.text_input.return_value = "bank"
    ui.statuses = [IndexStatus("stale", 5, "changed: D001")]
    search(ui, scenario)
    assert "Index (or reindex) this scenario first." in texts(ui.st.warning) and ui.searched == []


def test_search_failure_is_reported_and_clears_old_results(ui, scenario):
    search(ui, scenario)
    ui.st.dataframe.reset_mock()
    ui.hits = ValueError("query of 600 tokens exceeds the 512-token limit")
    search(ui, scenario)
    assert "Search failed: ValueError: query of 600 tokens" in texts(ui.st.error)
    assert app.RESULTS_KEY not in ui.st.session_state
    ui.st.dataframe.assert_not_called()


# ---------------------------------------------------------------------- pure helpers


def test_rank_check():
    sc = make_scenario()
    ex = ExampleQuery("a_normal", "q", "D004")
    hits = [hit("D001", 0.9), hit("D004", 0.8)]
    assert app.rank_check(None, sc, "q", None, hits) == (False, None)
    assert app.rank_check(ex, sc, " q ", None, hits) == (True, 2)
    assert app.rank_check(ex, sc, "q", "remittance_advice", hits[1:]) == (True, 1)
    assert app.rank_check(ex, sc, "q", "memo", hits) == (False, None)
    assert app.rank_check(ex, sc, "q2", None, hits) == (False, None)
    assert app.rank_check(ex, sc, "q", None, []) == (True, None)


def test_cached_resources_wrap_model_and_client(monkeypatch):
    monkeypatch.setattr(app, "BgeEmbedder", lambda: "bge")
    monkeypatch.setattr(app, "connect", lambda: "client")
    app.get_embedder.clear()
    app.get_qdrant.clear()
    assert app.get_embedder() == "bge" and app.get_qdrant() == "client"
    app.get_embedder.clear()
    app.get_qdrant.clear()


def test_qdrant_url_default(monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert app.qdrant_url() == "http://127.0.0.1:6333"
