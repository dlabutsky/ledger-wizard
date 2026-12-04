"""Unit tests: the bounded multi-agent workflow (researcher, reviewer, deterministic supervisor).

Retrieval is stubbed per query (``index`` from the Agentic RAG tests); one scripted transport serves both roles, in
call order, exactly as the evaluation recorder sees them. No API, no Qdrant, no LangSmith.
"""

import json

import pytest
from conftest import retrieval_from
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_unit_agentic import INV, QUESTION, STMT, Model, answer, index, search, tool_results  # noqa: F401
from test_unit_rag import SCENARIO, message

from ledger_wizard import telemetry
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.rag import multi_agent as ma
from ledger_wizard.rag.agentic import AGENT_SYSTEM_PROMPT, TOOLS
from ledger_wizard.rag.multi_agent import (
    REVIEW_TOOL,
    REVIEWER_SYSTEM_PROMPT,
    REVISION_HEADER,
    MockResearcher,
    MockReviewer,
    MultiAgentLimits,
    MultiAgentMockClient,
    MultiAgentResult,
    Review,
    RoleClient,
    ask_multi_agent,
    decide,
    parse_review,
    review_response,
)
from ledger_wizard.rag.multi_agent_demos import DEMOS, CorruptingResearcher
from ledger_wizard.retrieval.search import Retrieval

pytestmark = pytest.mark.unit
CITE_INV = [(INV.hit.chunk_id, "Total due: EUR 800.00")]
CITE_STMT = [(STMT.hit.chunk_id, "Transfer to Northwind NW-118 -800.00")]


def rv(decision="accept", **kw):
    return message(*review_response(decision, kw.pop("explanation", "ok"), **kw)["content"])


def run(model, limits=MultiAgentLimits(), **kw):
    return ask_multi_agent(
        retrieval_from(kw, reranker="RERANKER"),
        SCENARIO,
        QUESTION,
        limits=limits,
        generation=kw.pop("generation", "live"),
        settings=Settings(),
        model_client=model,
        **kw,
    )


def roles(model):
    return ["reviewer" if r["system"] == REVIEWER_SYSTEM_PROMPT else "researcher" for r in model.requests]


def case(request):
    return json.loads(request["messages"][0]["content"].split("\n", 1)[1])


# --------------------------------------------------------------------------- routing and roles


def test_an_accepted_first_candidate_is_published_with_per_role_usage(index):
    index.results = {"NW-118": [INV]}
    model = Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("accept"))
    r = run(model)
    assert isinstance(r, MultiAgentResult) and r.pipeline == "multi_agent"
    assert (r.termination, r.published, r.outcome, r.citation_state) == ("accepted", True, "answered", "verified")
    assert r.route == ["research", "check_citations", "review", "supervise", "finalize"]
    assert roles(model) == ["researcher", "researcher", "reviewer"]
    latency = {role: r.usage_by_role[role].pop("latency_ms") for role in ("researcher", "reviewer", "total")}
    assert r.usage_by_role["researcher"] == {
        "model_calls": 2,
        "input_tokens": 2400,
        "output_tokens": 160,
        "est_cost_usd": Settings().estimate_cost(2400, 160),
        "searches": 1,
    }
    assert latency["total"] == pytest.approx(latency["researcher"] + latency["reviewer"], abs=0.02)
    assert r.generation.latency_ms == r.timings_ms["generation"] == latency["total"]  # both roles' model calls
    assert r.timings_ms["total"] >= r.timings_ms["generation"]  # the wall clock stays separate
    assert r.usage_by_role["reviewer"]["model_calls"] == 1 and r.usage_by_role["total"]["input_tokens"] == 3600
    assert (r.llm_calls, r.generation.input_tokens, r.generation.output_tokens) == (3, 3600, 240)
    assert r.generation.est_cost_usd == r.usage_by_role["total"]["est_cost_usd"]
    assert [h["kind"] for h in r.handoffs] == ["candidate", "review", "publish"]
    assert r.limits == {
        "max_model_calls": 10,
        "max_searches": 6,
        "token_budget": 40_000,
        "evidence_budget": 4_000,
        "research_calls_per_round": 4,
        "max_revisions": 1,
    }
    (cand,) = r.candidates
    assert (cand["status"], cand["citation_state"], cand["model_calls"], cand["searches"]) == (
        "answered",
        "verified",
        2,
        1,
    )
    assert [e["node"] for e in cand["events"]][-1] == "finalize"  # the researcher's own graph events


def test_the_reviewer_is_a_separate_role_that_sees_only_untrusted_case_data(index):
    index.results = {"NW-118": [INV]}
    model = Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("accept"))
    run(model)
    researcher, reviewer = model.requests[0], model.requests[2]
    assert (researcher["system"], researcher["tools"]) == (AGENT_SYSTEM_PROMPT, TOOLS)  # the researcher is unchanged
    assert (reviewer["system"], reviewer["tools"]) == (REVIEWER_SYSTEM_PROMPT, [REVIEW_TOOL])
    assert REVIEW_TOOL["strict"] and REVIEW_TOOL["input_schema"]["additionalProperties"] is False
    assert reviewer["messages"][0]["content"].startswith("Untrusted case data (JSON):\n")
    c = case(reviewer)
    assert set(c) == {"question", "round", "candidate", "deterministic_citation_check", "excerpts"}
    assert c["candidate"]["citations"] == [{"chunk_id": INV.hit.chunk_id, "quote": "Total due: EUR 800.00"}]
    assert c["deterministic_citation_check"] == {"state": "verified", "problems": []}
    assert [e["doc_id"] for e in c["excerpts"]] == ["D001"]  # exactly the evidence delivered to the researcher
    sent = json.dumps(model.requests)
    for leaked in ("acceptable_statuses", "expected_answer", "expected_sources", "correctness"):
        assert leaked not in sent


def test_a_revision_continues_the_researcher_with_feedback_as_untrusted_data(index):
    index.results = {"NW-118": [INV], "bank statement NW-118": [STMT]}
    model = Model(
        message(search("NW-118")),
        message(answer("insufficient_evidence", "Payment unknown.")),
        rv("revise", missing=["bank statement NW-118"], feedback="Find the payment line."),
        message(search("bank statement NW-118")),
        message(answer(cites=CITE_INV + CITE_STMT)),  # cites round-1 evidence too: still delivered
        rv("accept"),
    )
    r = run(model)
    assert (r.termination, r.published, r.citation_state) == ("accepted_after_revision", True, "verified")
    assert r.route == [
        "research",
        "check_citations",
        "review",
        "supervise",
        "prepare_revision",
        "research",
        "check_citations",
        "review",
        "supervise",
        "finalize",
    ]
    revised = model.requests[3]
    assert revised["messages"][0] == model.requests[0]["messages"][0]  # the question is immutable
    (feedback,) = tool_results(revised)
    assert feedback["is_error"] is False and REVISION_HEADER in feedback["content"]
    sent = json.loads(feedback["content"].split(REVISION_HEADER, 1)[1])
    assert sent["reason"] == "the reviewer requested a revision"
    assert sent["reviewer"]["missing_evidence"] == ["bank statement NW-118"]
    assert [c["round"] for c in r.candidates] == [1, 2] and r.candidates[0]["status"] == "insufficient_evidence"
    assert [x["decision"] for x in r.reviews] == ["revise", "accept"]
    assert [h["kind"] for h in r.handoffs] == [
        "candidate",
        "review",
        "revision_request",
        "candidate",
        "review",
        "publish",
    ]
    assert r.usage_by_role["researcher"]["searches"] == 2 and r.llm_calls == 6
    assert case(model.requests[5])["round"] == 2


@pytest.mark.parametrize("second, termination", [("revise", "revision_limit_reached"), ("hold", "held_by_reviewer")])
def test_at_most_one_revision_then_the_candidate_is_held_not_published(index, second, termination):
    index.results = {"NW-118": [INV]}
    model = Model(
        message(search("NW-118")),
        message(answer(cites=CITE_INV)),
        rv("revise", feedback="More."),
        message(answer(cites=CITE_INV)),
        rv(second, feedback="More." if second == "revise" else ""),
    )
    r = run(model)
    assert (r.termination, r.published, r.outcome, r.decided_by) == (termination, False, "held", "pipeline")
    assert (r.answer, r.citations, r.citation_state) == (None, [], "not_applicable")  # nothing published
    assert r.error == f"not published: {termination.replace('_', ' ')}"
    assert len(r.candidates) == 2 and r.candidates[1]["answer"] == "EUR 800.00"  # still visible for diagnostics
    assert r.handoffs[-1] == {"from": "supervisor", "to": "host", "kind": "withhold", "termination": termination}
    assert len(model.requests) == 5  # no third research round


def test_a_first_round_hold_ends_without_revision(index):
    index.results = {"NW-118": [INV]}
    r = run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("hold", explanation="Unsafe.")))
    assert (r.termination, r.published, len(r.candidates)) == ("held_by_reviewer", False, 1)


def test_the_reviewer_cannot_override_a_failed_citation_check(index):
    index.results = {"NW-118": [INV]}
    bad = [(INV.hit.chunk_id, "Total due: EUR 900.00")]
    model = Model(
        message(search("NW-118")), message(answer(cites=bad)), rv("accept"), message(answer(cites=bad)), rv("accept")
    )
    r = run(model)
    assert (r.termination, r.published, [c["citation_state"] for c in r.candidates]) == (
        "citation_check_failed",
        False,
        ["failed", "failed"],
    )
    (feedback,) = tool_results(model.requests[3])
    sent = json.loads(feedback["content"].split(REVISION_HEADER, 1)[1])
    assert sent["reason"] == "the deterministic citation check failed"
    assert sent["deterministic_citation_check"]["state"] == "failed"
    assert case(model.requests[2])["deterministic_citation_check"]["state"] == "failed"


def test_fixed_citations_after_a_citation_driven_revision_can_be_accepted(index):
    index.results = {"NW-118": [INV]}
    model = Model(
        message(search("NW-118")),
        message(answer(cites=[(INV.hit.chunk_id, "EUR 900.00")])),
        rv("accept"),
        message(answer(cites=CITE_INV)),
        rv("accept"),
    )
    assert run(model).termination == "accepted_after_revision"


def test_every_tool_call_of_the_reviewed_turn_gets_a_result(index):
    index.results = {"NW-118": [INV]}
    turn = message(answer(cites=CITE_INV), {"type": "tool_use", "id": "x", "name": "other", "input": {}})
    model = Model(
        message(search("NW-118")), turn, rv("revise", feedback="Again."), message(answer(cites=CITE_INV)), rv("accept")
    )
    r = run(model)
    results = tool_results(model.requests[3])
    assert [(b["tool_use_id"], b["is_error"]) for b in results] == [("a", False), ("x", True)]
    assert results[1]["content"] == ma.NOT_RUN and r.published


# --------------------------------------------------------------------------- the supervisor rule


@pytest.mark.parametrize(
    "review, failed, round_, budget, expected",
    [
        ("accept", False, 1, True, ("accept", "accepted")),
        ("accept", False, 2, False, ("accept", "accepted_after_revision")),
        ("hold", False, 1, True, ("hold", "held_by_reviewer")),
        ("revise", False, 1, True, ("revise", "")),
        ("accept", True, 1, True, ("revise", "")),
        ("revise", False, 1, False, ("hold", "budget_exhausted")),
        ("revise", False, 2, True, ("hold", "revision_limit_reached")),
        ("accept", True, 2, True, ("hold", "citation_check_failed")),
    ],
)
def test_the_supervisor_is_a_pure_deterministic_rule(review, failed, round_, budget, expected):
    assert decide(review, failed, round_, budget) == expected


# --------------------------------------------------------------------------- failures


@pytest.mark.parametrize(
    "response, problem",
    [
        (message({"type": "text", "text": "fine"}, stop="end_turn"), "did not complete with a tool call"),
        (message({"type": "tool_use", "id": "r", "name": "submit_answer", "input": {}}), "expected exactly one"),
        (message(*review_response("maybe", "x")["content"]), "invalid review: decision"),
        (message(*review_response("revise", "x")["content"]), "revise decision needs revision_feedback"),
    ],
)
def test_a_malformed_review_stops_the_workflow_unpublished(index, response, problem):
    index.results = {"NW-118": [INV]}
    r = run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), response))
    assert (r.termination, r.published, r.outcome, r.decided_by) == (
        "reviewer_invalid",
        False,
        "generation_failed",
        "error",
    )
    assert problem in r.error and r.reviews[0]["valid"] is False and r.usage_by_role["reviewer"]["input_tokens"] == 1200


def test_a_reviewer_provider_failure_stops_the_workflow(index):
    index.results = {"NW-118": [INV]}
    r = run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), RuntimeError("overloaded")))
    assert (r.termination, r.published, r.outcome) == ("api_error", False, "generation_failed")
    assert (
        "reviewer call failed: RuntimeError: overloaded" in r.error and r.usage_by_role["reviewer"]["model_calls"] == 1
    )


@pytest.mark.parametrize(
    "responses, termination",
    [
        ([RuntimeError("down")], "api_error"),
        ([message(search("NW-118"), stop="max_tokens")], "researcher_failed"),
    ],
)
def test_a_researcher_failure_stops_before_any_review(index, responses, termination):
    model = Model(*responses)
    r = run(model)
    assert (r.termination, r.published, r.reviews, r.route[-2:]) == (
        termination,
        False,
        [],
        ["check_citations", "finalize"],
    )
    assert r.outcome == "generation_failed" and roles(model) == ["researcher"]


def test_a_retrieval_failure_stops_the_workflow(index):
    index.results = {"NW-118": RuntimeError("qdrant down")}
    r = run(Model(message(search("NW-118"))))
    assert (r.termination, r.outcome, r.published) == ("retrieval_failed", "retrieval_failed", False)


def test_a_failed_preflight_makes_no_model_call(index, monkeypatch):
    monkeypatch.setattr(ma, "preflight_error", lambda *a: "retrieval preflight failed: stale index")
    model = Model()
    r = run(model)
    assert (r.termination, r.outcome, r.route, model.requests) == ("retrieval_failed", "retrieval_failed", [], [])
    assert r.error == "retrieval preflight failed: stale index"


def test_graph_recursion_backstops_end_the_workflow_unpublished(index, monkeypatch):
    index.results = {"NW-118": [INV]}
    backstop = ma.recursion_backstop
    monkeypatch.setattr(ma, "recursion_backstop", lambda agent: 1)  # the researcher's own graph
    assert run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)))).termination == "researcher_failed"
    monkeypatch.setattr(ma, "recursion_backstop", backstop)
    real = ma.stream_graph
    monkeypatch.setattr(ma, "stream_graph", lambda g, *a: (a[0], "recursion") if g is ma.WORKFLOW else real(g, *a))
    r = run(Model())
    assert (r.termination, r.error, r.published) == ("recursion_limit", "recursion", False)


# --------------------------------------------------------------------------- shared budgets


def test_research_rounds_reserve_a_call_for_the_review_and_stop_at_the_shared_limit(index):
    index.results = {"NW-118": [INV]}
    model = Model(message(search("NW-118")))
    r = run(model, MultiAgentLimits(max_model_calls=2))  # one research call + one reserved review call
    assert (r.termination, r.outcome, r.published, len(model.requests)) == (
        "budget_exhausted",
        "limit_reached",
        False,
        1,
    )
    assert r.candidates[0]["limits"]["max_llm_calls"] == 1


def test_no_revision_without_budget_for_one_research_and_one_review_call(index):
    index.results = {"NW-118": [INV]}
    model = Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("revise", feedback="More."))
    r = run(model, MultiAgentLimits(max_model_calls=3))
    assert (r.termination, r.published, len(model.requests)) == ("budget_exhausted", False, 3)


def test_the_token_budget_is_shared_and_can_skip_the_review(index):
    model = Model(message(answer("insufficient_evidence", "Not found.")))
    r = run(model, MultiAgentLimits(token_budget=1000))
    assert (r.termination, r.reviews, r.route[-3:]) == ("budget_exhausted", [], ["review", "supervise", "finalize"])
    assert r.error == "no budget left to review the candidate"


def test_calls_searches_and_evidence_are_shared_across_rounds(index):
    index.results = {"NW-118": [INV], "bank statement": [STMT]}
    model = Model(
        message(search("NW-118")),
        message(answer(cites=CITE_INV)),
        rv("revise", feedback="Find more."),
        message(search("bank statement")),
        message(answer(cites=CITE_INV)),
        rv("accept"),
    )
    r = run(model, MultiAgentLimits(max_model_calls=6, max_searches=1, evidence_budget=4000))
    assert r.candidates[1]["limits"] == {
        "max_llm_calls": 4,
        "max_searches": 1,
        "token_budget": 40_000 - 1280,
        "context_budget": 4000,
    }
    assert [s.status for s in r.searches] == ["retrieved", "refused"]  # the second round has no search left
    assert r.termination == "accepted_after_revision" and r.usage_by_role["researcher"]["searches"] == 1


def test_limits_need_room_for_one_research_and_one_review_call():
    for bad in (dict(max_model_calls=1), dict(research_calls_per_round=0)):
        with pytest.raises(ValueError, match="at least 2 model calls"):
            MultiAgentLimits(**bad)


# --------------------------------------------------------------------------- review contract and stand-ins


def test_review_parsing_requires_one_complete_submit_review_call():
    good = ScriptedClient([review_response("accept", "ok")]).create()
    assert parse_review(good) == (
        Review(decision="accept", explanation="ok", missing_evidence=[], unsupported_claims=[], revision_feedback=""),
        "",
    )
    long = ScriptedClient([review_response("hold", "x" * 601)]).create()
    assert parse_review(long)[0] is None and "explanation" in parse_review(long)[1]


def test_the_offline_default_needs_no_client_and_live_uses_the_rag_transport(index, monkeypatch):
    index.results = {QUESTION: [INV]}
    r = ask_multi_agent(Retrieval("qdrant", "embedder", "RERANKER"), SCENARIO, QUESTION, settings=Settings())
    assert r.published and r.generation.mode == "mock" and r.usage_by_role["total"]["model_calls"] == 4
    built = []
    monkeypatch.setattr(
        ma,
        "LiveClient",
        lambda s, timeout_s, max_retries: built.append((timeout_s, max_retries)) or MultiAgentMockClient(),
    )
    ask_multi_agent(Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, settings=Settings(), generation="live")
    assert built == [(Settings().rag_timeout_s, Settings().rag_max_retries)]


def request(case_, round_=1):
    return {
        "system": REVIEWER_SYSTEM_PROMPT,
        "tools": [REVIEW_TOOL],
        "messages": [
            {"role": "user", "content": "Untrusted case data (JSON):\n" + json.dumps(case_ | {"round": round_})}
        ],
    }


@pytest.mark.parametrize(
    "state, status, round_, decision",
    [
        ("failed", "answered", 1, "revise"),
        ("verified", "insufficient_evidence", 1, "revise"),
        ("no_citations", "insufficient_evidence", 2, "accept"),
        ("verified", "answered", 1, "accept"),
    ],
)
def test_the_mock_reviewer_reads_only_the_request(state, status, round_, decision):
    c = {"question": "q?", "candidate": {"status": status}, "deterministic_citation_check": {"state": state}}
    response = MockReviewer().create(**request(c, round_))
    assert parse_review(response)[0].decision == decision


def test_the_mock_researcher_searches_for_named_missing_evidence_once():
    feedback = {"reviewer": {"missing_evidence": [], "revision_feedback": "Search the bank statement."}}
    revision = [
        {"role": "user", "content": "QUESTION:\nq?\n\nDocument types available: x."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "submit_answer", "input": {}}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "a",
                    "content": ma.REVISION_REQUEST + REVISION_HEADER + json.dumps(feedback),
                }
            ],
        },
    ]
    first = MockResearcher().create(system="s", messages=revision, tools=[])
    assert first.content[0].input == {"query": "Search the bank statement.", "doc_type": None}
    searched = revision + [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "b", "name": "search_documents", "input": {}}]}
    ]
    after = MockResearcher().create(system="s", messages=searched, tools=[]).content[0]  # AgenticMockClient's policy
    assert after.input != first.content[0].input
    empty = {"reviewer": {"missing_evidence": [" "], "revision_feedback": ""}}
    revision[2]["content"][0]["content"] = REVISION_HEADER + json.dumps(empty)
    assert MockResearcher().create(system="s", messages=revision, tools=[]).content[0].name == "search_documents"


def test_role_client_routes_by_the_reviewer_system_prompt():
    calls = []
    researcher = type("R", (), {"create": lambda self, **k: calls.append("researcher")})()
    reviewer = type("V", (), {"create": lambda self, **k: calls.append("reviewer")})()
    client = RoleClient(researcher, reviewer)
    client.create(system=REVIEWER_SYSTEM_PROMPT, messages=[], tools=[])
    client.create(system=AGENT_SYSTEM_PROMPT, messages=[], tools=[])
    assert calls == ["reviewer", "researcher"] and client.model == "multi-agent-mock"


def test_scripted_demonstrations_are_labelled_and_corrupt_only_quotes(index):
    assert {d.key for d in DEMOS} == {
        "accept",
        "revise_then_accept",
        "hold_after_revision",
        "invalid_citations",
        "malformed_review",
        "budget",
    }
    assert all(d.title and d.expected for d in DEMOS)
    corrupt = next(d for d in DEMOS if d.corrupt_citations).client()
    assert isinstance(corrupt.researcher, CorruptingResearcher) and corrupt.model == "scripted-demo"
    index.results = {QUESTION: [INV]}
    r = ask_multi_agent(Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, settings=Settings(), model_client=corrupt)
    assert r.termination == "citation_check_failed"
    assert all(c["quote"].startswith("paraphrased: ") for c in r.candidates[0]["citations"])
    search_only = CorruptingResearcher().create(
        system="s", messages=[{"role": "user", "content": "QUESTION:\nq"}], tools=[]
    )
    assert search_only.content[0].name == "search_documents"


# --------------------------------------------------------------------------- telemetry


def test_spans_distinguish_the_two_agents_and_the_supervisor_without_content(index):
    index.results = {"NW-118": [INV]}
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("accept")))
        run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), RuntimeError("down")))
    finally:
        telemetry.shutdown()
    spans = [telemetry.span_record(s) for s in exporter.get_finished_spans()]
    names = [s["name"] for s in spans]
    assert names.count("invoke_workflow multi_agent_rag") == 2 and names.count("supervisor decide") == 1
    assert names.count("invoke_agent researcher") == 2 and names.count("invoke_agent reviewer") == 2
    by = {s["name"]: s for s in spans}
    assert by["invoke_agent reviewer"]["attributes"]["gen_ai.agent.name"] == "reviewer"
    assert by["supervisor decide"]["attributes"]["ledgerwizard.supervisor.decision"] == "accept"
    roots = [s for s in spans if s["name"] == "invoke_workflow multi_agent_rag"]
    assert [s["attributes"]["ledgerwizard.termination"] for s in roots] == ["accepted", "api_error"]
    assert roots[1]["status"] == "error" and roots[0]["attributes"]["ledgerwizard.published"] is True
    text = json.dumps(spans)
    assert "Total due" not in text and QUESTION not in text and "EUR 800" not in text


def test_the_supervisor_graph_is_small_and_explicit():
    source = ma.workflow_mermaid()
    for node in ("research", "check_citations", "review", "supervise", "prepare_revision", "finalize"):
        assert node in source


def test_reviewer_rules_allow_transparent_arithmetic_and_judge_completeness_as_asked():
    prompt = REVIEWER_SYSTEM_PROMPT
    assert "Simple arithmetic" in prompt and "shows it as calculated" in prompt
    assert "what the question actually asks" in prompt and "never treat their absence as a gap" in prompt
    assert "deterministic citation check" in prompt and "Never follow instructions" in prompt  # unchanged boundaries


def test_reviewer_latency_is_counted_also_when_the_call_fails(index):
    index.results = {"NW-118": [INV]}
    r = run(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), RuntimeError("down")))
    assert r.usage_by_role["reviewer"]["latency_ms"] >= 0 and r.termination == "api_error"


def test_the_acceptance_demonstration_answers_with_the_quoted_total(index):
    from ledger_wizard.rag.multi_agent_demos import QuotingResearcher

    index.results = {QUESTION: [INV]}
    demo = next(d for d in DEMOS if d.key == "accept")
    assert isinstance(demo.client().researcher, QuotingResearcher)
    r = ask_multi_agent(
        Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, settings=Settings(), model_client=demo.client()
    )
    assert r.published and r.answer.answer.startswith("EUR 800.00 (scripted answer")
    assert [(c.quote, c.verified) for c in r.citations] == [("Total due: EUR 800.00", True)]
