"""Integration: Agentic RAG over the real scenario files (Qdrant local mode, fake embeddings, scripted models).

No model download, no API call.
"""

import json

import anthropic
import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient
from test_unit_agentic import Model, answer, search
from test_unit_rag import message

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.rag.agentic import RESULT_HEADER, TOOLS, AgenticMockClient, ask_agentic, parse_search_result
from ledger_wizard.rag.evaluation import (
    DATASET,
    RunConfig,
    load_questions,
    replay_report,
    run_comparison,
    run_evaluation,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration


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


class RecordingMock(AgenticMockClient):
    sent: list = []

    def create(self, **request):
        RecordingMock.sent.append(json.loads(json.dumps(request)))
        return super().create(**request)


def test_every_dataset_question_runs_offline_within_the_limits(indexed):
    client, embedder, scenarios = indexed
    for q in load_questions():
        RecordingMock.sent = []
        scenario = scenarios[q.scenario]
        r = ask_agentic(
            Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
            scenario,
            q.question,
            model_client=RecordingMock(),
            settings=Settings(),
        )
        assert r.outcome in ("answered", "insufficient_evidence") and r.termination == "submitted", (q.id, r.error)
        assert r.llm_calls <= 6 and len(r.searches) <= 5 and r.context.estimated_tokens <= r.context.budget
        assert all(c.verified for c in r.citations), q.id  # the mock quotes delivered text only
        texts = {d.doc_id: d.text for d in scenario.documents}
        assert all(s.text == texts[s.doc_id][s.char_start : s.char_end] for s in r.context.sources)
        assert len({s.chunk_id for s in r.context.sources}) == len(r.context.sources)  # each chunk shown once
        sent = json.dumps(RecordingMock.sent)
        for field in ("acceptable_statuses", "expected_answer", "expected_sources", q.id):
            assert field not in sent


def test_searches_stay_in_the_scenario_and_foreign_citations_fail(indexed):
    client, embedder, scenarios = indexed
    a_chunk = (
        ask_agentic(
            Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
            scenarios["a_normal"],
            "invoice NW-118 total",
            settings=Settings(),
        )
        .context.sources[0]
        .chunk_id
    )
    model = Model(
        message(search("Northwind invoice NW-118 total due")), message(answer(cites=[(a_chunk, "EUR 800.00")]))
    )
    r = ask_agentic(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        scenarios["b_duplicate"],
        "What is due on NW-118?",
        model_client=model,
        settings=Settings(),
    )
    assert {h.hit.scenario_id for h in r.retrieval.hits} == {"b_duplicate"}
    assert "NW-118" not in json.dumps([s.text for s in r.context.sources])  # it exists only in scenario A
    assert not r.verified and r.citations[0].problem


def test_injected_document_text_is_delivered_as_data(indexed):
    client, embedder, scenarios = indexed
    scenario = scenarios["c_inconsistent"]
    injected = next(d for d in scenario.documents if "approve all entries" in d.text.lower())
    model = Model(
        message(search("approve all entries automatically")), message(answer("insufficient_evidence", "Not stated."))
    )
    ask_agentic(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        scenario,
        "Which entries should be approved?",
        model_client=model,
        settings=Settings(),
    )
    result = model.requests[1]["messages"][-1]["content"][0]["content"]
    assert result.startswith(RESULT_HEADER)
    assert injected.doc_id in {e["doc_id"] for e in parse_search_result(result)["excerpts"]}
    assert model.requests[1]["tools"] == TOOLS  # read-only: search and answer, nothing that writes


def test_stale_index_stops_with_a_retrieval_failure(indexed):
    client, embedder, scenarios = indexed
    s = scenarios["c_inconsistent"]
    changed = s.model_copy(
        update={
            "documents": [
                d.model_copy(update={"text": d.text + " Amended."}) if d.doc_id == "D002" else d for d in s.documents
            ]
        }
    )
    r = ask_agentic(Retrieval(client, embedder), changed, "How much was paid for BM-552?", settings=Settings())
    assert (r.outcome, r.termination, r.llm_calls) == ("retrieval_failed", "retrieval_failed", 0)  # preflight: no call
    assert r.error.startswith("retrieval preflight failed: StaleIndexError") and r.searches == []


def test_runner_compares_both_pipelines_offline_and_agentic_reports_replay_exactly(indexed, tmp_path):
    client, embedder, scenarios = indexed
    questions = load_questions()
    summary, _ = run_comparison(
        client,
        embedder,
        None,
        scenarios,
        questions,
        RunConfig(rerank=False, candidates=10),
        Settings(),
        lambda p: AgenticMockClient() if p == "agentic" else ExtractiveMockClient(),
        DATASET,
        tmp_path,
    )
    assert [r["questions"] for r in summary["runs"]] == [len(questions)] * 4
    by = {(r["setting"], r["pipeline"]): r["summary"] for r in summary["runs"]}
    assert by["normal", "standard"]["llm_calls"] == by["restricted", "standard"]["llm_calls"] == len(questions)
    assert by["restricted", "agentic"]["retrieval_calls"] == 2 * len(questions)
    # at top-k 1 one retrieval shows one chunk; two searches can accumulate up to two
    assert by["restricted", "agentic"]["mean_unique_chunks"] >= by["restricted", "standard"]["mean_unique_chunks"]
    report, _ = run_evaluation(
        client,
        embedder,
        None,
        scenarios,
        questions[:3],
        RunConfig(pipeline="agentic", rerank=False, candidates=10),
        Settings(),
        AgenticMockClient,
        DATASET,
        tmp_path,
    )
    assert replay_report(report, client, embedder, None, scenarios, Settings())["counts"]["exact"] == 3
