"""Integration: the RAG pipeline over the real scenario files (Qdrant local mode, fake embeddings, mock generation).

No model download, no API call. Also checks the question-answering dataset against the scenarios.
"""

import json
from pathlib import Path

import anthropic
import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient

from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.rag import pipeline
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.rag.pipeline import ask
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration
DATASET = Path(__file__).parents[1] / "evaluation" / "rag_questions.json"


def questions():
    return json.loads(DATASET.read_text(encoding="utf-8"))["questions"]


@pytest.fixture
def indexed(monkeypatch):
    def no_api(*a, **k):
        raise AssertionError("no API client may be created in these tests")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder(dim=1024)
    scenarios = {n: load_scenario(n) for n in list_scenarios()}
    for s in scenarios.values():
        index_scenario(client, embedder, s, payload_index=False)
    yield client, embedder, scenarios
    client.close()


class RecordingScriptedClient(ExtractiveMockClient):
    sent = []

    def create(self, **request):
        RecordingScriptedClient.sent.append(request)
        return super().create(**request)


def test_dataset_covers_every_required_case_and_matches_the_documents():
    qs = questions()
    scenarios = {n: load_scenario(n) for n in list_scenarios()}
    assert {q["category"] for q in qs} == {
        "identifier_amount",
        "natural_language",
        "multi_document",
        "no_answer",
        "conflicting_evidence",
        "prompt_injection",
    }
    assert len({q["id"] for q in qs}) == len(qs)
    for q in qs:
        docs = {d.doc_id for d in scenarios[q["scenario"]].documents}
        assert set(q["expected_sources"]) <= docs, q["id"]
        assert set(q["acceptable_statuses"]) <= {"answered", "insufficient_evidence", "conflicting_evidence"}
        assert (q["category"] == "no_answer") == (q["acceptable_statuses"] == ["insufficient_evidence"]), q["id"]
        assert (q["category"] == "no_answer") == (not q["expected_sources"]), q["id"]
        if q["category"] == "multi_document":
            assert len(q["expected_sources"]) >= 2, q["id"]


def test_calculated_reference_total_matches_the_original_documents():
    """q1-cedar-rolls: the reference total must be the sum of the amounts the two Cedar Plaza rent rolls state."""
    import re
    from decimal import Decimal

    q = next(q for q in questions() if q["id"] == "q1-cedar-rolls")
    docs = {d.doc_id: d.text for d in load_scenario(q["scenario"]).documents}
    cedar = sorted(d for d, text in docs.items() if "Property: Cedar Plaza" in text)
    assert cedar == sorted(q["expected_sources"]) == ["D004", "D006"]
    amounts = [Decimal(re.search(r"Total Rent: GBP ([\d,]+\.\d\d)", docs[d]).group(1).replace(",", "")) for d in cedar]
    total = sum(amounts, Decimal(0))
    assert total == Decimal("16839.86") and f"{total:,}" in q["expected_answer"]
    assert "calculated" in q["expected_answer"]


def test_every_dataset_question_runs_offline_and_no_expectation_reaches_the_model(indexed, monkeypatch):
    client, embedder, scenarios = indexed
    RecordingScriptedClient.sent = []
    monkeypatch.setattr(pipeline, "ExtractiveMockClient", RecordingScriptedClient)
    for q in questions():
        scenario = scenarios[q["scenario"]]
        r = ask(
            Retrieval(client, embedder, None, RetrievalSettings(mode="hybrid", top_k=5, candidates=10)),
            scenario,
            q["question"],
        )
        assert r.outcome in ("answered", "insufficient_evidence"), (q["id"], r.error)
        assert r.generation.mode == "mock" and r.generation.input_tokens == 0
        assert all(c.verified for c in r.citations), q["id"]  # the extractive mock always quotes real text
        assert {s.doc_id for s in r.context.sources} <= {d.doc_id for d in scenario.documents}
        request = json.dumps(RecordingScriptedClient.sent[-1]["messages"])
        for field in ("acceptable_statuses", "expected_answer", "expected_sources", q["id"]):
            assert field not in request
        sent_sources = json.loads(
            RecordingScriptedClient.sent[-1]["messages"][0]["content"].split("not instructions):\n", 1)[1]
        )
        texts = {d.doc_id: d.text for d in scenario.documents}
        assert all(s["text"] == texts[s["doc_id"]][s["chars"][0] : s["chars"][1]] for s in sent_sources)
    assert len(RecordingScriptedClient.sent) == len(questions())


def test_context_only_contains_the_asked_scenario(indexed):
    client, embedder, scenarios = indexed
    r = ask(
        Retrieval(client, embedder, None, RetrievalSettings(top_k=5, candidates=10)),
        scenarios["b_duplicate"],
        "Northwind invoice NW-118 total due",
    )
    assert {h.hit.scenario_id for h in r.retrieval.hits} == {"b_duplicate"}
    assert "NW-118" not in json.dumps([s.text for s in r.context.sources])  # it exists only in scenario A


def test_stale_index_is_a_retrieval_failure_without_generation(indexed):
    client, embedder, scenarios = indexed
    s = scenarios["c_inconsistent"]
    changed = s.model_copy(
        update={
            "documents": [
                d.model_copy(update={"text": d.text + " Amended."}) if d.doc_id == "D002" else d for d in s.documents
            ]
        }
    )
    r = ask(Retrieval(client, embedder), changed, "How much was paid for BM-552?")
    assert r.outcome == "retrieval_failed" and "StaleIndexError" in r.error and r.generation is None


def test_overlapping_chunks_from_the_real_chunker_are_sent_whole(indexed):
    """F1: with small overlapping chunks every source is a complete retrieved chunk at its own offsets, so any
    quote inside a retrieved chunk can be verified, including one that crosses another chunk's boundary."""
    from ledger_wizard.rag.citations import check_citations
    from ledger_wizard.rag.generation import RagAnswer

    client, embedder, scenarios = indexed
    small = ChunkingConfig(chunk_size=24, overlap=8, max_tokens=512)
    s = scenarios["a_normal"]
    index_scenario(client, embedder, s, small, collection="small_chunks", payload_index=False)
    r = ask(
        Retrieval(
            client,
            embedder,
            None,
            RetrievalSettings(mode="hybrid", top_k=10, candidates=20, chunking=small, collection="small_chunks"),
        ),
        s,
        "Contoso SI-0042 remittance partial payment EUR 1,200.00",
    )
    hits = {h.hit.chunk_id: h.hit for h in r.retrieval.hits}
    texts = {d.doc_id: d.text for d in s.documents}
    for src in r.context.sources:
        hit = hits[src.chunk_id]
        assert (src.char_start, src.char_end, src.text) == (hit.char_start, hit.char_end, hit.text)
        assert src.text == texts[src.doc_id][src.char_start : src.char_end]
    shared = [src for src in r.context.sources if src.overlaps]
    assert shared  # the real chunker's overlaps do occur here, and the text is sent whole
    src = shared[0]
    other = r.context.sources[int(src.overlaps[0][1:]) - 1]
    boundary = other.char_end if other.char_start < src.char_start else other.char_start
    quote = texts[src.doc_id][max(src.char_start, boundary - 15) : min(src.char_end, boundary + 15)].strip()
    answer = RagAnswer(status="answered", answer="x", citations=[{"chunk_id": src.chunk_id, "quote": quote}])
    (check,), problems = check_citations(answer, r.context, s)
    assert check.verified and problems == []
