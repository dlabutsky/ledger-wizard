"""Smoke test: real BGE model (FastEmbed, CPU) + real Qdrant server. Opt-in only.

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
    assert all(doc.text[c.start:c.end] == c.text and c.token_count <= 512 for c in chunks)


def test_index_search_isolation_idempotency_and_reindex(env):
    client, e, col = env
    reports = {n: index_scenario(client, e, load_scenario(n), collection=col) for n in SCENARIOS}
    total = client.count(col, exact=True).count
    assert total == sum(r.chunks for r in reports.values())

    # paraphrased queries with an identifiable source document
    assert search_documents(client, e, load_scenario("b_duplicate"), "confirmation that the bank carried out the transfer "
                            "to the consultant", top_k=3, collection=col)[0].doc_id == "D002"
    assert search_documents(client, e, load_scenario("fb_cov_pro_q1_0080"), "reminder about record keeping before the files "
                            "are archived", collection=col)[0].doc_id == "D007"
    assert search_documents(client, e, load_scenario("a_normal"), "price offer for office furniture that is not a bill",
                            collection=col)[0].doc_id == "D005"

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
