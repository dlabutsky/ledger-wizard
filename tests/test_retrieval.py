"""Integration: retrieval over the real scenario files with Qdrant local mode (in-memory).

Fake deterministic embeddings (no model download); real Qdrant filtering, upsert and delete
semantics. Payload indexes are skipped because local mode ignores them.
"""

import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient

from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.store import (
    COLLECTION,
    PAYLOAD_FIELDS,
    IncompatibleIndexError,
    StaleIndexError,
    index_scenario,
    index_status,
    search_documents,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def qdrant():
    client = QdrantClient(":memory:")
    yield client
    client.close()


def index_all(client, embedder, chunking=ChunkingConfig()):
    return {
        n: index_scenario(client, embedder, load_scenario(n), chunking, payload_index=False) for n in list_scenarios()
    }


def all_points(client):
    points, _ = client.scroll(COLLECTION, limit=1000, with_payload=True)
    return points


def test_all_scenarios_index_with_safe_payload_only(qdrant, fake_embedder):
    reports = index_all(qdrant, fake_embedder)
    assert set(reports) >= {"a_normal", "b_duplicate", "c_inconsistent", "fb_cov_hea_m1_0060"}
    points = all_points(qdrant)
    assert len(points) == sum(r.chunks for r in reports.values()) == sum(r.points_after for r in reports.values())
    for p in points:
        assert set(p.payload) == set(PAYLOAD_FIELDS)
        doc = next(d for d in load_scenario(p.payload["scenario_id"]).documents if d.doc_id == p.payload["doc_id"])
        assert doc.text[p.payload["char_start"] : p.payload["char_end"]] == p.payload["text"]
    blob = " ".join(str(p.payload) for p in points).lower()
    for forbidden in ("posting_doc", "distractor_doc", "expected_entries", "mock_run", "toolu_", "scenario_notes"):
        assert forbidden not in blob


def test_reindexing_is_idempotent(qdrant, fake_embedder):
    first = index_all(qdrant, fake_embedder)
    ids = sorted(p.id for p in all_points(qdrant))
    second = index_all(qdrant, fake_embedder)
    assert sorted(p.id for p in all_points(qdrant)) == ids
    assert all(r.points_before == r.points_after == first[n].points_after for n, r in second.items())


def test_repeated_doc_ids_stay_isolated_per_scenario(qdrant, fake_embedder):
    index_all(qdrant, fake_embedder)
    for scenario_id in ("a_normal", "b_duplicate", "c_inconsistent"):
        hits = search_documents(
            qdrant, fake_embedder, load_scenario(scenario_id), "supplier invoice total due", top_k=50
        )
        assert hits and {h.scenario_id for h in hits} == {scenario_id}
        assert len(hits) == len(load_scenario(scenario_id).documents)  # all chunks of that scenario, no others


def test_search_ranks_by_shared_content_and_filters_doc_type(qdrant):
    wide = FakeEmbedder(dim=1024)  # fewer hash collisions: ranking reflects shared words
    index_all(qdrant, wide)
    hits = search_documents(qdrant, wide, load_scenario("a_normal"), "Closing balance 2026-03-31 TRX-55107 Contoso")
    assert hits[0].doc_id == "D003" and hits[0].score >= hits[-1].score and len(hits) == 5
    only = search_documents(qdrant, wide, load_scenario("a_normal"), "invoice", doc_type="supplier_quote")
    assert [h.doc_id for h in only] == ["D005"]


def test_changed_document_replaces_chunks_and_removes_stale_ones(qdrant, fake_embedder):
    small = ChunkingConfig(chunk_size=20, overlap=4)
    scenario = load_scenario("b_duplicate")
    before = index_scenario(qdrant, fake_embedder, scenario, small, payload_index=False)
    d3 = next(d for d in scenario.documents if d.doc_id == "D003")
    d3.text = "Closing balance 2026-02-28: 4,000.00"  # much shorter: fewer chunks
    scenario.documents = [d for d in scenario.documents if d.doc_id != "D002"]  # one document removed
    after = index_scenario(qdrant, fake_embedder, scenario, small, payload_index=False)
    points = [p for p in all_points(qdrant) if p.payload["scenario_id"] == "b_duplicate"]
    assert after.points_before == before.points_after and after.points_after == len(points) == after.chunks
    assert {p.payload["doc_id"] for p in points} == {"D001", "D003"}
    assert [p.payload["text"] for p in points if p.payload["doc_id"] == "D003"] == [d3.text]


def test_incompatible_configuration_is_rejected_not_mixed(qdrant, fake_embedder):
    scenario = load_scenario("a_normal")
    index_scenario(qdrant, fake_embedder, scenario, payload_index=False)
    with pytest.raises(IncompatibleIndexError, match="chunk=256/32"):
        index_scenario(qdrant, fake_embedder, scenario, ChunkingConfig(chunk_size=128), payload_index=False)
    with pytest.raises(IncompatibleIndexError, match="expected 8-dim cosine"):
        index_scenario(qdrant, FakeEmbedder(dim=8), scenario, payload_index=False)
    assert qdrant.collection_exists(COLLECTION) and len(all_points(qdrant)) == 5  # nothing deleted


def test_search_refuses_stale_index_until_reindexed(qdrant, fake_embedder):
    """Regression (F2): results and offsets must refer to the current document version."""
    scenario = load_scenario("b_duplicate")
    index_scenario(qdrant, fake_embedder, scenario, payload_index=False)
    assert index_status(qdrant, fake_embedder, scenario).state == "indexed"

    scenario.documents[0].text = "INVOICE KC-2026-031 corrected. Total due: EUR 1,100.00"
    status = index_status(qdrant, fake_embedder, scenario)
    assert status.state == "stale" and status.detail == "changed: D001"
    with pytest.raises(StaleIndexError, match="changed: D001"):
        search_documents(qdrant, fake_embedder, scenario, "invoice total")

    index_scenario(qdrant, fake_embedder, scenario, payload_index=False)
    (top,) = search_documents(qdrant, fake_embedder, scenario, "corrected invoice total 1,100.00", top_k=1)
    assert top.doc_id == "D001" and scenario.documents[0].text[top.char_start : top.char_end] == top.text
    assert index_status(qdrant, fake_embedder, load_scenario("a_normal")).state == "not_indexed"  # isolation


def test_explicit_non_default_chunking_is_supported_and_enforced(qdrant, fake_embedder):
    small = ChunkingConfig(chunk_size=24, overlap=4)
    scenario = load_scenario("fb_cov_pro_q1_0080")
    report = index_scenario(qdrant, fake_embedder, scenario, small, payload_index=False)
    assert report.chunks > len(scenario.documents)  # real multi-chunk documents
    hits = search_documents(qdrant, fake_embedder, scenario, "memo document retention", top_k=3, chunking=small)
    assert hits and all(scenario_doc(scenario, h.doc_id)[h.char_start : h.char_end] == h.text for h in hits)
    with pytest.raises(IncompatibleIndexError, match="chunk=24/4"):
        search_documents(qdrant, fake_embedder, scenario, "memo")  # default chunking: refused, not mixed


def scenario_doc(scenario, doc_id):
    return next(d.text for d in scenario.documents if d.doc_id == doc_id)
