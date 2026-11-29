"""Demonstration queries with the document a reader would expect to be found.

The expectations are for display and later comparison (BM25, hybrid search, reranking);
they are never indexed and never influence ranking. Observed with bge-small-en-v1.5
(Checkpoint 5.2): all expected documents are in the top 3; one is not ranked first.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExampleQuery:
    scenario_id: str
    query: str
    expected_doc_id: str
    note: str = ""


EXAMPLES = (
    ExampleQuery("a_normal", "How much did the customer pay towards the consulting bill, and what is still "
                 "outstanding?", "D004",
                 "Known miss: dense retrieval ranks the remittance advice 3rd, behind both invoices. "
                 "Kept as a baseline for BM25, hybrid search and reranking."),
    ExampleQuery("a_normal", "price offer for office furniture that is not a bill", "D005"),
    ExampleQuery("a_normal", "monthly charge for computer maintenance from the IT vendor", "D001"),
    ExampleQuery("b_duplicate", "confirmation that the bank carried out the transfer to the consultant", "D002"),
    ExampleQuery("c_inconsistent", "supplier says the payment covered the whole bill", "D002"),
    ExampleQuery("fb_cov_hea_m1_0060", "what was billed for the visit of Marcus Lee", "D004"),
    ExampleQuery("fb_cov_pro_m1_0075", "maintenance bill from the property service company", "D003"),
    ExampleQuery("fb_cov_pro_q1_0080", "reminder about record keeping before the files are archived", "D007"),
)


def examples_for(scenario_id: str) -> list[ExampleQuery]:
    return [e for e in EXAMPLES if e.scenario_id == scenario_id]


def expected_rank(expected_doc_id: str, ranked_doc_ids: list[str]) -> int | None:
    """1-based rank of the first chunk from the expected document, or None if absent."""
    return next((i for i, d in enumerate(ranked_doc_ids, 1) if d == expected_doc_id), None)
