"""Integration: the multi-agent workflow over the real scenario files (Qdrant local mode, fake embeddings, offline
stand-ins and scripted reviewer responses). No model download, no API call, no LangSmith."""

import json

import anthropic
import pytest
from conftest import FakeEmbedder
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from qdrant_client import QdrantClient

from ledger_wizard import telemetry
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.rag.evaluation import RecordingClient, RunConfig, load_questions, replay_report, run_evaluation
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.rag.multi_agent import REVIEWER_SYSTEM_PROMPT, MultiAgentMockClient, ask_multi_agent
from ledger_wizard.rag.multi_agent_demos import DEMOS
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def indexed():
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder(dim=1024)
    scenarios = {n: load_scenario(n) for n in list_scenarios()}
    for s in scenarios.values():
        index_scenario(client, embedder, s, payload_index=False)
    yield client, embedder, scenarios
    client.close()


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("no API client may be created in these tests")

    monkeypatch.setattr(anthropic, "Anthropic", refuse)


@pytest.mark.parametrize("demo", DEMOS, ids=[d.key for d in DEMOS])
def test_every_scripted_demonstration_reaches_its_documented_end(indexed, demo):
    client, embedder, scenarios = indexed
    r = ask_multi_agent(
        Retrieval(client, embedder, None, RetrievalSettings(top_k=demo.top_k, candidates=10)),
        scenarios[demo.scenario],
        demo.question,
        limits=demo.limits,
        settings=Settings(),
        model_client=demo.client(),
    )
    assert r.termination == demo.expected
    assert r.published == (demo.expected in ("accepted", "accepted_after_revision"))
    assert (r.answer is not None) == r.published and r.candidates  # held candidates stay visible
    assert r.usage_by_role["total"]["model_calls"] <= demo.limits.max_model_calls
    assert r.usage_by_role["researcher"]["searches"] <= demo.limits.max_searches
    assert sum(s.estimated_tokens for s in r.context.sources) <= demo.limits.evidence_budget
    assert len(r.candidates) <= 2 and {h.hit.scenario_id for h in r.retrieval.hits} == {demo.scenario}


def test_dataset_questions_never_publish_failed_citations_and_never_leak_references(indexed):
    client, embedder, scenarios = indexed
    for q in load_questions():
        recorder = RecordingClient(MultiAgentMockClient())
        r = ask_multi_agent(
            Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
            scenarios[q.scenario],
            q.question,
            settings=Settings(),
            model_client=recorder,
        )
        assert not r.published or r.citation_state in ("verified", "no_citations"), q.id
        sent = json.dumps([c["request"] for c in recorder.calls])
        for field in ("acceptable_statuses", "expected_answer", "expected_sources", q.id):
            assert field not in sent, q.id
        reviewer = [c["request"] for c in recorder.calls if c["request"]["system"] == REVIEWER_SYSTEM_PROMPT]
        assert len(reviewer) == len(r.reviews) >= 1, q.id


def test_the_researcher_is_the_unchanged_langgraph_agent(indexed):
    client, embedder, scenarios = indexed
    scenario, question = scenarios["a_normal"], "What is the total due on invoice NW-118?"
    alone, team = RecordingClient(MultiAgentMockClient()), RecordingClient(MultiAgentMockClient())
    first_round = AgentConfig(max_llm_calls=4, max_searches=6, token_budget=40_000, context_budget=4_000)
    single = ask_langgraph(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        scenario,
        question,
        settings=Settings(),
        model_client=alone,
        agent=first_round,
    )  # the limits the first round runs under
    multi = ask_multi_agent(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        scenario,
        question,
        settings=Settings(),
        model_client=team,
    )
    researcher = [c["request"] for c in team.calls if c["request"]["system"] != REVIEWER_SYSTEM_PROMPT]
    assert researcher == [c["request"] for c in alone.calls]  # same prompt, tools, question and evidence
    assert (multi.answer, multi.citations) == (single.answer, single.citations) and multi.published
    assert multi.candidates[0]["limits"] == first_round.__dict__  # derived from the shared limits


def test_multi_agent_evaluation_runs_record_both_roles_and_replay_exactly(indexed, tmp_path):
    client, embedder, scenarios = indexed
    questions = [q for q in load_questions() if q.id in ("a-total-nw118", "q1-cedar-rolls", "c-injection")]
    config = RunConfig(
        pipeline="multi_agent",
        rerank=False,
        candidates=10,
        max_llm_calls=10,
        max_searches=6,
        token_budget=40_000,
        context_budget=4000,
    )
    report, _ = run_evaluation(
        client,
        embedder,
        None,
        scenarios,
        questions,
        config,
        Settings(),
        MultiAgentMockClient,
        load_questions.__defaults__[0],
        tmp_path,
    )
    assert report["status"] == "complete" and len(report["questions"]) == 3
    replayed = replay_report(json.loads(json.dumps(report)), client, embedder, None, scenarios, Settings())
    assert replayed["counts"] == {"exact": 3, "diagnostic": 0, "not_reproduced": 0}
    assert replayed["trajectory_counts"]["different"] == 0


def test_spans_separate_the_roles_and_carry_no_document_content(indexed):
    client, embedder, scenarios = indexed
    demo = next(d for d in DEMOS if d.key == "revise_then_accept")
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        r = ask_multi_agent(
            Retrieval(client, embedder, None, RetrievalSettings(top_k=demo.top_k, candidates=10)),
            scenarios[demo.scenario],
            demo.question,
            settings=Settings(),
            model_client=demo.client(),
        )
    finally:
        telemetry.shutdown()
    spans = [telemetry.span_record(s) for s in exporter.get_finished_spans()]
    names = [s["name"] for s in spans]
    assert names.count("invoke_agent researcher") == 2 and names.count("invoke_agent reviewer") == 2
    assert names.count("supervisor decide") == 2 and names.count("invoke_workflow multi_agent_rag") == 1
    root = next(s for s in spans if s["name"] == "invoke_workflow multi_agent_rag")
    ids = {s["span_id"] for s in spans}
    assert all(s["parent_id"] in ids for s in spans if s is not root)  # one trace, no orphans
    assert root["attributes"]["ledgerwizard.rounds"] == 2 and r.published
    text = json.dumps(spans)
    for d in scenarios[demo.scenario].documents:
        for line in d.text.splitlines():
            assert len(line) < 20 or line not in text
    assert demo.question not in text
