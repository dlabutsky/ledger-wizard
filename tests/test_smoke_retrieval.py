"""Smoke test: real BGE model and cross-encoder reranker (FastEmbed, CPU) + real Qdrant server. Opt-in only.

    $env:LEDGERWIZARD_SMOKE = "1"; uv run pytest -m smoke -v

Needs the model in the local cache (downloaded on first use) and a running Qdrant at
QDRANT_URL (default http://127.0.0.1:6333). Uses its own temporary collection, which it
deletes afterwards; `ledgerwizard_documents` and any other collections are not touched.
"""

import os
import uuid

import pytest

from ledger_wizard.ingestion import load_scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig, chunk_text
from ledger_wizard.retrieval.cli import connect
from ledger_wizard.retrieval.embedding import BgeEmbedder
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import StaleIndexError, index_scenario, index_status, search_documents

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(os.environ.get("LEDGERWIZARD_SMOKE") != "1", reason="set LEDGERWIZARD_SMOKE=1"),
]
SCENARIOS = ["a_normal", "b_duplicate", "fb_cov_pro_q1_0080"]


@pytest.fixture(scope="module")
def env():
    client, embedder = connect(), BgeEmbedder()
    collection = f"ledgerwizard_smoke_{uuid.uuid4().hex[:8]}"
    yield client, embedder, collection
    if client.collection_exists(collection):
        client.delete_collection(collection)


def test_real_embeddings_are_normalized_384_dim(env):
    _, e, _ = env
    vecs = e.embed_passages(["Supplier invoice total due EUR 800.00", "Weather in the Alps"])
    assert [len(v) for v in vecs] == [384, 384]
    assert all(abs(sum(x * x for x in v) - 1.0) < 1e-3 for v in vecs)
    assert e.count_tokens("invoice " * 600) > 512  # measured without silent truncation
    with pytest.raises(ValueError, match="exceeds"):
        e.embed_query("invoice " * 600)


def test_real_tokenizer_chunks_keep_exact_text(env):
    _, e, _ = env
    doc = load_scenario("fb_cov_pro_q1_0080").documents[0]
    chunks = chunk_text(doc.text, e, ChunkingConfig(chunk_size=64, overlap=16))
    assert len(chunks) > 1
    assert all(doc.text[c.start : c.end] == c.text and c.token_count <= 512 for c in chunks)


def test_index_search_isolation_idempotency_and_reindex(env):
    client, e, col = env
    reports = {n: index_scenario(client, e, load_scenario(n), collection=col) for n in SCENARIOS}
    total = client.count(col, exact=True).count
    assert total == sum(r.chunks for r in reports.values())

    # paraphrased queries with an identifiable source document
    assert (
        search_documents(
            client,
            e,
            load_scenario("b_duplicate"),
            "confirmation that the bank carried out the transfer to the consultant",
            top_k=3,
            collection=col,
        )[0].doc_id
        == "D002"
    )
    assert (
        search_documents(
            client,
            e,
            load_scenario("fb_cov_pro_q1_0080"),
            "reminder about record keeping before the files are archived",
            collection=col,
        )[0].doc_id
        == "D007"
    )
    assert (
        search_documents(
            client, e, load_scenario("a_normal"), "price offer for office furniture that is not a bill", collection=col
        )[0].doc_id
        == "D005"
    )

    # repeated doc IDs (D001..D003) never leak across scenarios
    for n in SCENARIOS:
        hits = search_documents(client, e, load_scenario(n), "invoice total", top_k=50, collection=col)
        assert {h.scenario_id for h in hits} == {n}

    # idempotent re-indexing
    for n in SCENARIOS:
        index_scenario(client, e, load_scenario(n), collection=col)
    assert client.count(col, exact=True).count == total

    # a changed document makes the index stale (search refused) until it is reindexed
    changed = load_scenario("b_duplicate")
    changed.documents[1].text = "Payment confirmation: the transfer of EUR 1,000.00 to Keller Consulting failed."
    assert index_status(client, e, changed, collection=col).state == "stale"
    with pytest.raises(StaleIndexError, match="changed: D002"):
        search_documents(client, e, changed, "the bank transfer failed", collection=col)
    index_scenario(client, e, changed, collection=col)
    top = search_documents(client, e, changed, "the bank transfer failed", top_k=1, collection=col)[0]
    assert top.doc_id == "D002" and "failed" in top.text
    assert client.count(col, exact=True).count == total


# ------------------------------------------------- Checkpoint 7: BM25, hybrid and reranking


@pytest.fixture(scope="module")
def reranker():
    from ledger_wizard.retrieval.rerank import CrossEncoderReranker, is_reranker_cached

    if not is_reranker_cached():
        pytest.skip("reranker not in the local cache; run `uv run ledger-wizard-retrieval eval` once to download it")
    return CrossEncoderReranker()


def test_real_reranker_orders_relevant_passages_first(reranker):
    q = "partial payment received from the customer"
    passages = [
        "Quotation total: EUR 900.00. This is not an invoice.",
        "we have today transferred EUR 1,200.00 as a partial payment of invoice SI-0042",
    ]
    scores = reranker.score(q, passages)
    assert scores[1] > scores[0] and all(abs(s) < 100 for s in scores)  # logits, not probabilities
    assert reranker.pair_tokens(q, passages[1]) < 512


def test_all_six_configurations_on_the_server(env, reranker):
    from ledger_wizard.retrieval.search import MODES, retrieve

    client, e, col = env
    a = load_scenario("a_normal")
    index_scenario(client, e, a, collection=col)
    for mode in MODES:
        for rr in (None, reranker):
            r = retrieve(client, e, a, "NW-118", mode, top_k=3, candidates=10, reranker=rr, collection=col)
            assert {h.hit.scenario_id for h in r.hits} == {"a_normal"}
            assert r.hits[0].hit.doc_id == "D001", (mode, rr)
            if mode != "dense":  # lexical evidence puts both documents quoting NW-118 first; plain dense
                # retrieval ranks the unrelated quote D005 second (an identifier is not a semantic match)
                assert {h.hit.doc_id for h in r.hits[:2]} == {"D001", "D003"}, (mode, rr)
            assert r.timings_ms["total"] >= r.timings_ms["retrieval"]
    miss = "How much did the customer pay towards the consulting bill, and what is still outstanding?"
    hybrid = retrieve(client, e, a, miss, "hybrid", top_k=3, candidates=10, reranker=reranker, collection=col)
    assert "D004" in [h.hit.doc_id for h in hybrid.hits]  # the known dense miss stays within the top 3


# ------------------------------------------------- Checkpoint 8: RAG (real retrieval, mock generation)


def test_rag_with_real_retrieval_and_mock_generation(env, reranker, monkeypatch):
    import anthropic

    from ledger_wizard.rag.pipeline import ask

    def no_api(*a, **k):
        raise AssertionError("mock generation must not create an API client")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client, e, col = env
    a = load_scenario("a_normal")
    index_scenario(client, e, a, collection=col)
    r = ask(
        Retrieval(client, e, reranker, RetrievalSettings(collection=col)), a, "What is the total due on invoice NW-118?"
    )
    assert r.outcome == "answered" and r.verified and r.generation.mode == "mock"
    assert r.citations and all(c.verified and c.doc_id in {"D001", "D003"} for c in r.citations)
    assert r.context.estimated_tokens <= r.context.budget and r.retrieval.reranked


def test_agentic_rag_with_real_retrieval_and_mock_generation(env, reranker, monkeypatch):
    import anthropic

    from ledger_wizard.config import Settings
    from ledger_wizard.rag.agentic import ask_agentic

    def no_api(*a, **k):
        raise AssertionError("mock generation must not create an API client")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client, e, col = env
    a = load_scenario("a_normal")
    index_scenario(client, e, a, collection=col)
    for top_k in (5, 1):
        r = ask_agentic(
            Retrieval(client, e, reranker, RetrievalSettings(top_k=top_k, collection=col)),
            a,
            "What is the total due on invoice NW-118?",
            settings=Settings(),
        )
        assert (r.outcome, r.termination, r.generation.mode) == ("answered", "submitted", "mock") and r.verified
        assert [s.status for s in r.searches] == ["retrieved", "retrieved"] and r.llm_calls == 3
        assert {h.hit.scenario_id for h in r.retrieval.hits} == {"a_normal"} and r.retrieval.reranked
        assert r.context.estimated_tokens <= r.context.budget
        assert all(len(s.retrieval.hits) <= top_k for s in r.searches)


def test_langgraph_rag_with_real_retrieval_and_the_offline_stand_in(env, reranker, monkeypatch):
    import anthropic

    from ledger_wizard.config import Settings
    from ledger_wizard.rag.agentic import ask_agentic
    from ledger_wizard.rag.evaluation import _behaviour, result_json
    from ledger_wizard.rag.langgraph_agentic import ask_langgraph

    def no_api(*a, **k):
        raise AssertionError("mock generation must not create an API client")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client, e, col = env
    a = load_scenario("a_normal")
    index_scenario(client, e, a, collection=col)
    for top_k in (5, 1):
        retrieval = Retrieval(client, e, reranker, RetrievalSettings(top_k=top_k, collection=col))
        args = (retrieval, a, "How much of invoice SI-0042 has been paid and how much is still outstanding?")
        kw = dict(settings=Settings())
        lg, native = ask_langgraph(*args, **kw), ask_agentic(*args, **kw)
        assert (lg.outcome, lg.termination, lg.generation.mode) == ("answered", "submitted", "mock") and lg.verified
        assert _behaviour(result_json(lg)) == _behaviour(result_json(native))
        assert [ev["node"] for ev in lg.events][-1] == "finalize" and lg.retrieval.reranked


def test_mcp_server_with_real_models_matches_local_retrieval(reranker, monkeypatch):
    """The real `python -m ledger_wizard.mcp_retrieval serve` over stdio (cached BGE + cross-encoder, in-memory
    index) returns exactly the local retrieval results, and a LangGraph run behaves the same through it."""
    import anthropic
    from qdrant_client import QdrantClient

    from ledger_wizard.config import Settings
    from ledger_wizard.mcp_retrieval.client import McpRetrieval, expected_config, server_parameters
    from ledger_wizard.rag.evaluation import _behaviour, result_json
    from ledger_wizard.rag.langgraph_agentic import ask_langgraph
    from ledger_wizard.retrieval.search import retrieve

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: pytest.fail("no API client"))
    s = load_scenario("fb_cov_pro_q1_0080")
    client, embedder = QdrantClient(":memory:"), BgeEmbedder()
    index_scenario(client, embedder, s, payload_index=False)
    question = "Which rent rolls are for Cedar Plaza, and what is the total rent across them?"
    config = expected_config(top_k=1)  # the host's intended configuration; the server must report exactly this
    with McpRetrieval(server_parameters(s.name, config), s, config) as backend:
        assert backend.preflight() == ""
        remote = backend.search("Cedar Plaza rent roll", "rent_roll")
        here = retrieve(client, embedder, s, "Cedar Plaza rent roll", "hybrid", 1, 20, "rent_roll", reranker)
        assert [(h.hit, h.rank, h.score) for h in remote.hits] == [(h.hit, h.rank, h.score) for h in here.hits]
        via_mcp = ask_langgraph(
            Retrieval(None, None, reranker, RetrievalSettings(top_k=1)),
            s,
            question,
            settings=Settings(),
            retrieval_backend=backend,
        )
    local = ask_langgraph(
        Retrieval(client, embedder, reranker, RetrievalSettings(top_k=1)), s, question, settings=Settings()
    )
    assert _behaviour(result_json(via_mcp)) == _behaviour(result_json(local)) and via_mcp.verified


def test_stateful_thread_with_review_over_real_retrieval_and_sqlite(env, reranker, monkeypatch, tmp_path):
    """Checkpoint 12: two turns and a review pause over the real Qdrant server, real BGE vectors and the real
    cross-encoder, checkpointed in a temporary SQLite file that is closed and reopened between steps."""
    import anthropic

    from ledger_wizard.config import Settings
    from ledger_wizard.rag.conversation import ThreadConfig, ask_in_thread, decide_review, new_thread_id, open_store

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: pytest.fail("no API client"))
    client, e, col = env
    a = load_scenario("a_normal")
    index_scenario(client, e, a, collection=col)
    config, db, tid = ThreadConfig(), tmp_path / "c.sqlite", new_thread_id()
    retrieval = Retrieval(client, e, reranker, RetrievalSettings(collection=col))
    with open_store(db) as saver:
        first = ask_in_thread(
            saver,
            tid,
            retrieval,
            a,
            "What is the total of invoice SI-0042?",
            config,
            new=True,
            settings=Settings(),
        )
    with open_store(db) as saver:
        paused = ask_in_thread(
            saver,
            tid,
            retrieval,
            a,
            "How much has been paid?",
            config,
            review=True,
            checkpoint_id=first.checkpoint_id,
            settings=Settings(),
        )
    assert (first.status, first.result.citation_state, paused.status, paused.turn) == (
        "completed",
        "verified",
        "paused",
        2,
    )
    with open_store(db) as saver:
        done = decide_review(
            saver,
            tid,
            a,
            {"thread_id": tid, "turn": 2, "decision": "approve", "review_id": paused.review["review_id"]},
            checkpoint_id=paused.checkpoint_id,
            settings=Settings(),
        )
    assert (done.status, done.published, [h["turn"] for h in done.history]) == ("approved", True, [1, 2])
    assert done.result == paused.result and done.result.retrieval.reranked  # the recorded candidate, restored


def test_observability_demo_with_real_models_and_mcp(monkeypatch, tmp_path, reranker):
    """Checkpoint 13: the local OpenTelemetry demo over the real cached models, including the question whose
    retrieval runs behind the stdio MCP server (host-side retrieval spans; reranking happens in the server)."""
    import anthropic
    from qdrant_client import QdrantClient

    from ledger_wizard import observability, telemetry

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: pytest.fail("no API client"))
    client = QdrantClient(":memory:")
    try:
        summary = observability.run_demo(tmp_path, client, BgeEmbedder(), reranker, mcp=True)
    finally:
        client.close()
    spans = telemetry.load_spans(summary["spans_file"])
    assert summary["outcomes"]["langgraph_mcp"] == "answered" and len(summary["traces"]) == 7
    transports = {s["attributes"].get("ledgerwizard.retrieval.transport") for s in spans if s["name"] == "retrieval"}
    assert transports == {"local", "mcp (stdio)"} and any(s["name"] == "rerank" for s in spans)
