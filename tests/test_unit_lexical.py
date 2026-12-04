"""Unit tests: lexical tokenization and BM25 ranking over in-memory chunks."""

import math

import pytest

from ledger_wizard.retrieval import lexical
from ledger_wizard.retrieval.lexical import _LuceneBM25, bm25_search, tokenize
from ledger_wizard.retrieval.store import SearchHit

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Invoice No: NW-118", ["invoice", "no", "nw-118", "nw", "118"]),
        ("KC-2026-031", ["kc-2026-031", "kc", "2026", "031"]),
        ("Total due: EUR 1,200.00", ["total", "due", "eur", "1200.00", "1200"]),
        ("$1,682.26 and GBP 57,028.77", ["1682.26", "gbp", "57028.77"]),
        ("2026-03-20 31/03/2025 1002-0060", ["2026-03-20", "31/03/2025", "1002-0060"]),
        ("12.5 and 3.10", ["12.5", "3.10"]),  # only a .00 amount also yields its integer part
        ("The invoices of the services", ["invoice", "service"]),
        ("business status analysis rows", ["business", "status", "analysis", "row"]),
        ("Page marker: D006", ["page", "marker", "d006"]),
        (
            "accounts.payable@contoso-retail.example",
            ["accounts.payable", "account", "payable", "contoso-retail.example", "contoso", "retail", "example"],
        ),
        ("sign-of-the-times", ["sign-of-the-times", "sign", "time"]),  # stop words dropped from parts too
        ("1,2345 and 12,345,678", ["1", "2345", "12345678"]),  # a comma not followed by exactly 3 digits stays
        ("... ? !", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def chunk(doc_id, text, doc_type="memo", index=0):
    return SearchHit(0.0, "s1", doc_id, doc_type, index, 0, len(text), text, 5)


CHUNKS = [
    chunk("D001", "Invoice NW-118 from Northwind IT Services, total EUR 800.00", "supplier_invoice"),
    chunk("D002", "Invoice SI-0042 to Contoso Retail AG, total EUR 3,000.00", "customer_invoice"),
    chunk("D003", "Bank statement: transfer NW-118 -800.00; incoming Contoso SI-0042 1,200.00", "bank_statement"),
    chunk("D004", "Remittance advice from Contoso: partial payment of SI-0042", "remittance_advice"),
]


def test_identifier_query_ranks_its_documents_and_ignores_the_rest():
    hits = bm25_search(CHUNKS, "NW-118", limit=10)
    assert [h.doc_id for h in hits] == ["D001", "D003"]
    assert hits[0].score > hits[1].score > 0  # the shorter chunk wins on length normalisation
    assert hits[0].text == CHUNKS[0].text and hits[0].chunk_index == 0  # chunk data is preserved


def test_amount_and_name_queries():
    assert [h.doc_id for h in bm25_search(CHUNKS, "1,200.00", 10)] == ["D003"]
    assert {h.doc_id for h in bm25_search(CHUNKS, "Contoso Retail", 10)} == {"D002", "D003", "D004"}
    assert bm25_search(CHUNKS, "Contoso Retail", 10)[0].doc_id == "D002"


def test_filter_is_applied_after_scoring_so_scores_do_not_change():
    unfiltered = {h.doc_id: h.score for h in bm25_search(CHUNKS, "Contoso SI-0042", 10)}
    filtered = bm25_search(CHUNKS, "Contoso SI-0042", 10, doc_type="bank_statement")
    assert [h.doc_id for h in filtered] == ["D003"] and filtered[0].score == unfiltered["D003"]


def test_no_shared_term_means_no_result_and_limit_applies():
    assert bm25_search(CHUNKS, "payroll salaries", 10) == []
    assert len(bm25_search(CHUNKS, "invoice", 1)) == 1


def test_ties_are_ordered_by_document_and_chunk():
    same = [chunk("D2", "alpha", index=0), chunk("D1", "alpha", index=1), chunk("D1", "alpha", index=0)]
    assert [(h.doc_id, h.chunk_index) for h in bm25_search(same, "alpha", 10)] == [("D1", 0), ("D1", 1), ("D2", 0)]


@pytest.mark.parametrize("chunks", [[], [chunk("D1", "... ---")]])
def test_empty_or_termless_corpus_returns_nothing(chunks):
    assert bm25_search(chunks, "invoice", 10) == []


@pytest.mark.parametrize("query", ["", "the of and", "!!!"])
def test_query_without_terms_raises_a_specific_error(query):
    with pytest.raises(lexical.NoSearchableTermsError, match="no searchable terms") as err:
        bm25_search(CHUNKS, query, 10)
    assert isinstance(err.value, ValueError)  # still a ValueError for callers that only know that


def test_lucene_idf_stays_positive_for_common_terms():
    """Okapi IDF would be negative for a term in 3 of 4 chunks; Lucene's form is positive and rarer = higher."""
    bm25 = _LuceneBM25([["invoice", "a"], ["invoice", "b"], ["invoice", "c"], ["d"]], k1=lexical.K1, b=lexical.B)
    assert bm25.idf["invoice"] == pytest.approx(math.log(1 + 1.5 / 3.5))
    assert 0 < bm25.idf["invoice"] < bm25.idf["d"] == pytest.approx(math.log(1 + 3.5 / 1.5))
    assert all(s > 0 for s in bm25.get_scores(["invoice"])[:3])
