"""Unit tests: retrieval evaluation metrics, dataset loading, the evaluation loop (retrieval stubbed) and report."""

import json
from types import SimpleNamespace

import pytest

from ledger_wizard.retrieval import evaluation
from ledger_wizard.retrieval.evaluation import (
    ConfigReport,
    EvalQuery,
    format_report,
    load_queries,
    ranked_documents,
    recall_at,
    reciprocal_rank,
)
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit

pytestmark = pytest.mark.unit


def result(*docs, mode="dense", doc_type="memo", scores=None, total=10.0, rerank=None):
    hits = [
        RankedHit(SearchHit(0.0, "s", d, doc_type, c, 0, 1, "t", 1), rank=i, score=(scores or [1.0] * 9)[i - 1])
        for i, (d, c) in enumerate(docs, 1)
    ]
    timings = {"retrieval": total if rerank is None else total - rerank, "total": total}
    if rerank is not None:
        timings["rerank"] = rerank
    return RetrievalResult(mode, rerank is not None, hits, len(hits), timings)


# --------------------------------------------------------------------------- metrics


def test_ranked_documents_collapses_chunks_to_documents_in_rank_order():
    assert ranked_documents(result(("D2", 0), ("D1", 0), ("D2", 1), ("D3", 0))) == ["D2", "D1", "D3"]


def test_recall_and_reciprocal_rank():
    docs = ["D3", "D1", "D2"]
    assert recall_at(docs, ("D1", "D2"), 1) == 0.0
    assert recall_at(docs, ("D1", "D2"), 2) == 0.5
    assert recall_at(docs, ("D1", "D2"), 3) == 1.0
    assert reciprocal_rank(docs, ("D1", "D2")) == 0.5
    assert reciprocal_rank(docs, ("D9",)) == 0.0


def test_percentile_and_mean_helpers():
    assert evaluation._percentile([5.0, 1.0, 3.0, 2.0, 4.0], 0.95) == 5.0
    assert evaluation._percentile([7.0], 0.95) == 7.0
    assert evaluation._mean([]) is None and evaluation._mean([1.0, 2.0]) == 1.5


# --------------------------------------------------------------------------- dataset


def test_load_queries(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(
        json.dumps(
            {
                "queries": [
                    {"id": "a", "scenario": "s", "category": "name", "query": "Keller", "relevant": ["D1"]},
                    {
                        "id": "b",
                        "scenario": "s",
                        "category": "filtered",
                        "query": "x",
                        "relevant": [],
                        "doc_type": "memo",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_queries(path) == [
        EvalQuery("a", "s", "name", "Keller", ("D1",)),
        EvalQuery("b", "s", "filtered", "x", (), "memo"),
    ]


def test_load_queries_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "q.json"
    q = {"id": "a", "scenario": "s", "category": "name", "query": "q", "relevant": []}
    path.write_text(json.dumps({"queries": [q, q]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate query ids"):
        load_queries(path)


def test_dataset_lives_outside_the_package():
    assert evaluation.DATASET.parts[-2:] == ("evaluation", "retrieval_queries.json")


# ------------------------------------------------------------------------ evaluation


SCENARIOS = {"s": SimpleNamespace(documents=[SimpleNamespace(doc_id=d) for d in ("D1", "D2", "D3")])}
QUERIES = [
    EvalQuery("hit", "s", "name", "keller", ("D1",)),
    EvalQuery("second", "s", "paraphrase", "bank transfer", ("D2", "D3")),
    EvalQuery("filtered", "s", "filtered", "memo only", ("D1",), "memo"),
    EvalQuery("none", "s", "no_relevant", "payroll", ()),
]


@pytest.fixture
def stub(monkeypatch):
    calls = []
    answers = {
        "keller": lambda m, r: result(
            ("D1", 0), ("D2", 0), total=4.0 if not r else 30.0, rerank=None if not r else 25.0
        ),
        "bank transfer": lambda m, r: result(("D1", 0), ("D3", 0), ("D2", 0), total=6.0),
        "memo only": lambda m, r: result(("D2", 0), doc_type="bank_statement" if m == "bm25" else "memo", total=2.0),
        "payroll": lambda m, r: result() if m == "bm25" else result(("D3", 0), scores=[0.2], total=8.0),
    }

    def fake_retrieve(client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k):
        calls.append((query, mode, reranker, top_k, candidates, doc_type, rrf_k))
        return answers[query](mode, reranker is not None)

    monkeypatch.setattr(evaluation, "retrieve", fake_retrieve)
    return calls


def test_evaluate_reports_every_configuration(stub):
    reports = evaluation.evaluate(
        "client", "embedder", "RERANKER", QUERIES, SCENARIOS, top_k=3, candidates=7, rrf_k=11, repeats=2
    )
    assert [r.name for r in reports] == ["dense", "dense+rerank", "bm25", "bm25+rerank", "hybrid", "hybrid+rerank"]
    dense = reports[0]
    assert dense.ranked_queries == 3  # the no-relevant query is not in the ranking metrics
    assert dense.recall == pytest.approx({1: 1 / 3, 3: 2 / 3, 5: 2 / 3}, abs=1e-4)  # rounded to 4 decimals
    assert dense.mrr == pytest.approx((1 + 1 / 2 + 0) / 3, abs=1e-4)
    assert dense.by_category == {"filtered": 0.0, "name": 1.0, "paraphrase": 0.5}
    assert dense.misses == ["filtered"] and dense.filter_violations == 0
    assert (dense.no_relevant_queries, dense.no_relevant_returned, dense.no_relevant_top_score) == (1, 1, 0.2)
    assert dense.relevant_top_score == 1.0
    # totals 4, 6, 2, 8 ms over all four queries (latency includes the no-relevant query)
    assert dense.latency_ms == {"median_total": 5.0, "p95_total": 8.0, "mean_retrieval": 5.0, "mean_rerank": 0.0}
    assert reports[1].latency_ms["mean_rerank"] == pytest.approx(25 / 4, abs=0.1)  # only "keller" reranks here


def test_evaluate_counts_filter_violations_and_empty_results(stub):
    bm25 = evaluation.evaluate("c", "e", "R", QUERIES, SCENARIOS, repeats=1)[2]
    assert bm25.filter_violations == 1  # a bank_statement chunk returned for a memo-filtered query
    assert (bm25.no_relevant_returned, bm25.no_relevant_top_score) == (0, None)


def test_evaluate_warms_up_and_repeats(stub):
    evaluation.evaluate("c", "e", "R", QUERIES, SCENARIOS, top_k=3, candidates=7, rrf_k=11, repeats=2)
    assert len(stub) == 6 * (1 + 2 * len(QUERIES))  # one warm-up per configuration, then repeats per query
    assert stub[0] == ("keller", "dense", None, 3, 7, None, 11) and stub[9][2] == "R"


def test_evaluate_without_any_returned_hit_on_ranked_queries(monkeypatch):
    monkeypatch.setattr(evaluation, "retrieve", lambda *a: result(total=1.0))
    reports = evaluation.evaluate("c", "e", "R", QUERIES[:1], SCENARIOS, repeats=1)
    assert reports[0].relevant_top_score is None and reports[0].misses == ["hit"] and reports[0].mrr == 0.0


def test_evaluate_rejects_unknown_relevant_documents(stub):
    with pytest.raises(ValueError, match=r"bad: unknown relevant document\(s\) \['D9'\]"):
        evaluation.evaluate("c", "e", "R", [EvalQuery("bad", "s", "name", "keller", ("D9",))], SCENARIOS)


# ---------------------------------------------------------------------------- report


def test_format_report_is_ascii_and_separates_no_relevant_behaviour():
    good = ConfigReport(
        "dense",
        3,
        {1: 0.5, 3: 0.75, 5: 1.0},
        0.8,
        {"name": 1.0},
        ["q2"],
        0,
        2,
        1,
        0.31,
        0.62,
        {"median_total": 5.0, "p95_total": 9.0, "mean_retrieval": 5.0, "mean_rerank": 0.0},
    )
    empty = ConfigReport(
        "bm25",
        3,
        {1: 0.5, 3: 0.5, 5: 0.5},
        0.5,
        {"name": 0.5},
        [],
        1,
        2,
        0,
        None,
        None,
        {"median_total": 1.0, "p95_total": 2.0, "mean_retrieval": 1.0, "mean_rerank": 0.0},
    )
    text = format_report([good, empty], top_k=5, candidates=20)
    assert text.isascii()
    assert "Ranked queries: 3 | top-k 5 | candidates 20" in text
    assert "dense            0.500  0.750  1.000  0.800       1          0        5.0      9.0        0.0" in text
    assert "dense                 1/2             0.310               0.620" in text
    assert "bm25                  0/2                 -                   -" in text
    assert "  dense: q2" in text and "  bm25: -" in text
