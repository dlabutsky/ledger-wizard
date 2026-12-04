"""Integration: BM25, hybrid RRF and reranking over the real scenario files with Qdrant local mode.

Fake deterministic embeddings and a fake lexical-overlap reranker (no model download); real Qdrant,
real chunk loading, real BM25 and fusion. Also checks the evaluation dataset against the scenarios.
"""

import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient

from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.retrieval.evaluation import DATASET, evaluate, format_report, load_queries
from ledger_wizard.retrieval.lexical import tokenize
from ledger_wizard.retrieval.search import MODES, retrieve
from ledger_wizard.retrieval.store import IncompatibleIndexError, StaleIndexError, index_scenario

pytestmark = pytest.mark.integration


class OverlapReranker:
    """Deterministic stand-in for the cross-encoder: shared lexical terms with the query."""

    model_name = "overlap"

    def score(self, query, passages):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(p)))) for p in passages]


@pytest.fixture
def indexed():
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder(dim=1024)  # wide enough to avoid hash collisions between words
    scenarios = {n: load_scenario(n) for n in list_scenarios()}
    for s in scenarios.values():
        index_scenario(client, embedder, s, payload_index=False)
    yield client, embedder, scenarios
    client.close()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rerank", [False, True])
def test_every_mode_finds_an_identifier_and_stays_in_its_scenario(indexed, mode, rerank):
    client, embedder, scenarios = indexed
    r = retrieve(
        client,
        embedder,
        scenarios["b_duplicate"],
        "KC-2026-031",
        mode,
        top_k=3,
        candidates=10,
        reranker=OverlapReranker() if rerank else None,
    )
    assert r.hits and {h.hit.scenario_id for h in r.hits} == {"b_duplicate"}
    found = [h.hit.doc_id for h in r.hits]
    if mode == "dense":  # fake hashed embeddings: the invoice is found, the exact order is not meaningful
        assert "D001" in found
    else:  # lexical evidence: both documents quoting KC-2026-031 come first
        assert set(found[:2]) == {"D001", "D002"}
    for h in r.hits:  # text and offsets refer to the current document
        doc = next(d for d in scenarios["b_duplicate"].documents if d.doc_id == h.hit.doc_id)
        assert doc.text[h.hit.char_start : h.hit.char_end] == h.hit.text


def test_bm25_ignores_other_scenarios_with_the_same_identifier(indexed):
    """BILL-0001 exists in three FinBalance scenarios; only the asked scenario's chunk may be returned."""
    client, embedder, scenarios = indexed
    r = retrieve(client, embedder, scenarios["fb_cov_pro_m1_0075"], "BILL-0001", "bm25", top_k=5, candidates=10)
    assert [(h.hit.scenario_id, h.hit.doc_id) for h in r.hits][0] == ("fb_cov_pro_m1_0075", "D003")
    assert {h.hit.scenario_id for h in r.hits} == {"fb_cov_pro_m1_0075"}


def test_hybrid_deduplicates_and_keeps_both_component_ranks(indexed):
    client, embedder, scenarios = indexed
    r = retrieve(client, embedder, scenarios["a_normal"], "NW-118 Northwind invoice", "hybrid", top_k=5, candidates=5)
    ids = [h.hit.chunk_id for h in r.hits]
    assert len(ids) == len(set(ids))
    both = [h for h in r.hits if h.dense_rank and h.bm25_rank]
    assert both and all(h.rrf_score == pytest.approx(1 / (60 + h.dense_rank) + 1 / (60 + h.bm25_rank)) for h in both)
    assert r.hits[0].hit.doc_id in {"D001", "D003"}


@pytest.mark.parametrize("mode", MODES)
def test_document_type_filter_applies_in_every_mode(indexed, mode):
    client, embedder, scenarios = indexed
    r = retrieve(
        client,
        embedder,
        scenarios["a_normal"],
        "Contoso SI-0042",
        mode,
        top_k=5,
        candidates=10,
        doc_type="bank_statement",
    )
    assert [h.hit.doc_id for h in r.hits] == ["D003"]


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_refuses_a_stale_index(indexed, mode):
    client, embedder, scenarios = indexed
    s = scenarios["b_duplicate"]
    changed = s.model_copy(
        update={
            "documents": [
                d.model_copy(update={"text": d.text + "\nAmended."}) if d.doc_id == "D002" else d for d in s.documents
            ]
        }
    )
    with pytest.raises(StaleIndexError, match="changed: D002"):
        retrieve(client, embedder, changed, "PO-88213", mode, top_k=3, candidates=5)


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_refuses_an_incompatible_index(indexed, mode):
    client, _, scenarios = indexed
    with pytest.raises(IncompatibleIndexError):
        retrieve(client, FakeEmbedder(dim=16), scenarios["a_normal"], "NW-118", mode, top_k=3, candidates=5)


def test_stop_word_query_keeps_dense_results_in_hybrid_but_fails_in_bm25(indexed):
    from ledger_wizard.retrieval.lexical import NoSearchableTermsError

    client, embedder, scenarios = indexed
    s = scenarios["a_normal"]
    hybrid = retrieve(client, embedder, s, "is it the?", "hybrid", top_k=3, candidates=5)
    dense = retrieve(client, embedder, s, "is it the?", "dense", top_k=3, candidates=5)
    assert [h.hit.chunk_id for h in hybrid.hits] == [h.hit.chunk_id for h in dense.hits] and len(hybrid.hits) == 3
    assert hybrid.notes and dense.notes == []
    with pytest.raises(NoSearchableTermsError):
        retrieve(client, embedder, s, "is it the?", "bm25", top_k=3, candidates=5)


def test_bm25_returns_nothing_for_unrelated_words_while_dense_always_answers(indexed):
    client, embedder, scenarios = indexed
    s = scenarios["c_inconsistent"]
    assert retrieve(client, embedder, s, "payroll salaries", "bm25", top_k=3, candidates=5).hits == []
    assert len(retrieve(client, embedder, s, "payroll salaries", "dense", top_k=3, candidates=5).hits) == 3


# ------------------------------------------------------------------ evaluation dataset


def test_evaluation_dataset_matches_the_scenarios():
    queries = load_queries(DATASET)
    scenarios = {n: load_scenario(n) for n in list_scenarios()}
    assert {q.scenario for q in queries} == set(scenarios)  # all six scenarios are covered
    assert {q.category for q in queries} == {
        "identifier",
        "amount",
        "name",
        "paraphrase",
        "known_dense_miss",
        "filtered",
        "no_relevant",
    }
    for q in queries:
        docs = {d.doc_id: d for d in scenarios[q.scenario].documents}
        assert set(q.relevant) <= set(docs), q.id
        assert (q.category == "no_relevant") == (not q.relevant), q.id
        assert (q.category == "filtered") == (q.doc_type is not None), q.id
        if q.doc_type:
            assert all(docs[d].doc_type == q.doc_type for d in q.relevant), q.id
            assert any(d.doc_type == q.doc_type for d in docs.values()), q.id


def test_evaluation_runs_end_to_end_with_fakes(indexed):
    client, embedder, scenarios = indexed
    queries = [q for q in load_queries(DATASET) if q.scenario in ("a_normal", "b_duplicate")]
    reports = evaluate(client, embedder, OverlapReranker(), queries, scenarios, repeats=1)
    assert len(reports) == 6 and all(r.filter_violations == 0 for r in reports)
    bm25 = next(r for r in reports if r.name == "bm25")
    assert bm25.by_category["identifier"] == 1.0  # exact identifiers are BM25's strength
    assert all(r.no_relevant_queries == 2 for r in reports)
    text = format_report(reports, 5, 20)
    assert "hybrid+rerank" in text and "Queries without a relevant document" in text
