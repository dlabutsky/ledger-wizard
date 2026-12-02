"""Unit tests: stateful LangGraph conversations (thread memory, checkpoints, human review) and the JSON graph state.

Retrieval is stubbed per query and the model is a scripted transport (as in the agentic unit tests); checkpoints use
``InMemorySaver`` or a temporary SQLite file with the restricted serializer. No API, no Qdrant, no LangSmith.
"""

import dataclasses
import json
import sqlite3
from types import SimpleNamespace

import pytest
from conftest import make_context
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from test_unit_agentic import INV, QUESTION, STMT, Model, answer, index, search  # noqa: F401
from test_unit_mcp import CONFIG, DOCS, env  # noqa: F401
from test_unit_rag import SCENARIO, message

from ledger_wizard.config import Settings
from ledger_wizard.mcp_retrieval.client import McpRetrieval
from ledger_wizard.rag import agentic, conversation, graph_state
from ledger_wizard.rag.agentic import (
    AGENT_SYSTEM_PROMPT,
    HISTORY_HEADER,
    AgentConfig,
    AgenticMockClient,
    SearchRecord,
    _history_identifiers,
    task_message,
)
from ledger_wizard.rag.context import ContextSource
from ledger_wizard.rag.conversation import (
    MEMORY_CHARS,
    MEMORY_TURNS,
    CheckpointStoreError,
    ConversationError,
    IncompatibleThreadError,
    ReviewConflictError,
    ThreadConfig,
    ThreadNotFoundError,
    ask_in_thread,
    build_conversation_graph,
    decide_review,
    default_db_path,
    delete_thread,
    history_block,
    list_threads,
    new_thread_id,
    open_store,
    publish,
    publishable,
    remember,
    strict_serde,
    thread_info,
)
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.retrieval.search import RetrievalResult

pytestmark = pytest.mark.unit
SC = SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context())
DOC_TYPES = ["bank_statement", "memo", "supplier_invoice"]
CFG = ThreadConfig()
CITE_INV = (INV.hit.chunk_id, "Total due: EUR 800.00")
CITE_STMT = (STMT.hit.chunk_id, "Transfer to Northwind NW-118 -800.00")


def ask(saver, tid, model, question=QUESTION, *, new=False, **kw):
    return ask_in_thread(saver, tid, "qdrant", "embedder", kw.pop("scenario", SC), question, kw.pop("config", CFG),
                         new=new, settings=kw.pop("settings", Settings()), model_client=model, **kw)


def answered(*cites, query="NW-118 due"):
    return Model(message(search(query)), message(answer(cites=cites or [CITE_INV])))


def decision(paused_turn, verdict="approve", **changes):
    return {"thread_id": paused_turn.thread_id, "turn": paused_turn.turn, "review_id": paused_turn.review["review_id"],
            "decision": verdict, "reason": ""} | changes


def decide(saver, paused_turn, verdict="approve", checkpoint=None, **changes):
    return decide_review(saver, paused_turn.thread_id, changes.pop("scenario", SC), changes.pop("config", CFG),
                         decision(paused_turn, verdict, **changes), checkpoint_id=checkpoint or paused_turn.checkpoint_id,
                         settings=Settings())


@pytest.fixture
def saver():
    return InMemorySaver(serde=strict_serde())


@pytest.fixture
def tid():
    return new_thread_id()


def nodes(turn):
    return [e["node"] for e in turn.result.events]


# ------------------------------------------------------------------------------------- JSON graph state


def test_project_records_round_trip_through_plain_json():
    record = SearchRecord(1, 1, "q", None, "retrieved", repeat_of=None, delivered=["S1"],
                          retrieval=RetrievalResult("hybrid", True, [INV], 1, {"retrieval": 1.0}, ["n"]))
    as_json = json.loads(json.dumps(graph_state.search_to_json(record)))
    assert graph_state.search_from_json(as_json) == record
    bare = SearchRecord(2, 1, "q2", "memo", "invalid")
    assert graph_state.search_from_json(json.loads(json.dumps(graph_state.search_to_json(bare)))) == bare
    source = ContextSource("S1", "c1", "D001", "x", 0, 5, "abcde", 2, ("S0",), 2)
    assert graph_state.source_from_json(json.loads(json.dumps(graph_state.source_to_json(source)))) == source
    assert graph_state.hit_from_json(json.loads(json.dumps(graph_state.hit_to_json(STMT)))) == STMT
    seen = {("nw-118 due", None): 1, ("paid", "bank_statement"): 2}
    assert graph_state.seen_from_json(json.loads(json.dumps(graph_state.seen_to_json(seen)))) == seen


def test_the_strict_serializer_keeps_messages_and_refuses_other_objects():
    serde = strict_serde()
    messages = [HumanMessage("q", id="h1"), AIMessage("", id="a1", tool_calls=[{"name": "t", "args": {}, "id": "c1"}],
                                                     usage_metadata={"input_tokens": 3, "output_tokens": 1,
                                                                     "total_tokens": 4}),
                ToolMessage("r", tool_call_id="c1", status="error", id="t1")]
    back = serde.loads_typed(serde.dumps_typed(messages))
    assert [(type(m), m.id) for m in back] == [(type(m), m.id) for m in messages] and back == messages
    restored = serde.loads_typed(serde.dumps_typed(SearchRecord(1, 1, "q", None, "retrieved")))
    assert type(restored) is dict  # a project object is never reconstructed (no class loading)
    with pytest.raises(TypeError):
        serde.dumps_typed(object())  # and there is no pickle fallback


# ------------------------------------------------------------------------------------- memory


def test_memory_keeps_the_last_turns_clipped_and_under_the_size_cap():
    history = []
    for turn in range(1, 7):
        history = remember(history, turn, f"question {turn} " + "q" * 400, "a" * 900)
    assert [h["turn"] for h in history] == [4, 5, 6] and len(json.dumps(history)) <= MEMORY_CHARS  # cap dropped turn 3
    assert len(history[0]["question"]) == 300 and history[0]["answer"].endswith("…") and len(history[0]["answer"]) == 600
    short = []
    for turn in range(1, 7):
        short = remember(short, turn, f"q{turn}", "a")
    assert [h["turn"] for h in short] == [3, 4, 5, 6] and len(short) == MEMORY_TURNS
    assert history_block([]) == "" and history_block(short).startswith("\n\n" + HISTORY_HEADER)


def test_the_mock_resolves_follow_ups_only_from_a_history_block():
    task = task_message("How much was paid?", [])
    assert _history_identifiers(task) == []
    with_history = task + history_block([{"turn": 1, "question": "Total of SI-0042?", "answer": "a"},
                                         {"turn": 2, "question": "And the date?", "answer": "b"}])
    assert _history_identifiers(with_history) == ["si-0042", "0042"]  # the latest question that names something
    assert _history_identifiers(task + history_block([{"turn": 1, "question": "What?", "answer": "a"}])) == []
    request = AgenticMockClient().create(system="", messages=[{"role": "user", "content": with_history}], tools=[])
    assert request.content[0].input["query"] == "How much was paid? si-0042 0042"


# ------------------------------------------------------------------------------------- turns


def test_the_first_turn_sends_exactly_the_stateless_request(index, saver, tid):
    index.results = {"NW-118 due": [INV]}
    stateless_model, stateful_model = answered(), answered()
    stateless = ask_langgraph("qdrant", "embedder", SC, QUESTION, settings=Settings(), model_client=stateless_model)
    turn = ask(saver, tid, stateful_model, new=True)
    assert stateful_model.requests == stateless_model.requests  # prompt, task message, tools: unchanged
    assert stateful_model.requests[0]["system"] == AGENT_SYSTEM_PROMPT
    assert (turn.status, turn.published, turn.turn) == ("completed", True, 1)
    assert (turn.result.outcome, turn.result.citation_state) == (stateless.outcome, stateless.citation_state)
    assert nodes(turn)[-2:] == ["finalize", "publish"] and turn.history == [
        {"turn": 1, "question": QUESTION, "answer": "EUR 800.00"}]


def test_a_new_turn_gets_memory_as_context_but_no_earlier_evidence(index, saver, tid):
    index.results = {"NW-118 due": [INV], "NW-118 bank": [STMT]}
    first = ask(saver, tid, answered(), new=True)
    reused = Model(message(answer(cites=[CITE_INV])))  # cites turn 1's excerpt without retrieving it again
    second = ask(saver, tid, reused, "Was it paid?")
    (only,) = reused.requests[0]["messages"]  # one user message: no earlier tool calls or results
    assert only["content"] == task_message("Was it paid?", DOC_TYPES) + history_block(first.history)
    assert "NOT evidence" in only["content"] and INV.hit.text not in only["content"]
    r = second.result
    assert (second.turn, second.status, r.citation_state, r.llm_calls, r.searches, r.context.sources) == (
        2, "failed", "failed", 1, [], [])
    assert second.history == first.history  # a failed turn is never remembered
    fresh = Model(message(search("NW-118 bank")), message(answer(cites=[CITE_STMT])))
    third = ask(saver, tid, fresh, "Was it paid?")
    assert (third.status, third.result.citation_state, third.result.llm_calls) == ("completed", "verified", 2)
    assert [s.doc_id for s in third.result.context.sources] == ["D003"]  # only this turn's evidence
    assert [h["turn"] for h in third.history] == [1, 3]
    info = thread_info(saver, tid)
    assert [(r["turn"], r["status"]) for r in info.log] == [(1, "completed"), (2, "failed"), (3, "completed")]
    assert (info.status, info.turns, info.scenario, len(info.memory)) == ("completed", 3, "s1", 2)


def test_abstentions_are_published_but_not_remembered(index, saver, tid):
    turn = ask(saver, tid, Model(message(answer("insufficient_evidence", "Not stated."))), new=True)
    assert (turn.status, turn.published, turn.history) == ("completed", True, [])


def test_thread_existence_and_ids_are_checked(index, saver, tid):
    with pytest.raises(ThreadNotFoundError, match="no conversation"):
        ask(saver, tid, Model())
    with pytest.raises(ThreadNotFoundError, match="invalid thread id"):
        ask(saver, "../x", Model(), new=True)
    ask(saver, tid, answered(), new=True)
    with pytest.raises(ConversationError, match="already exists"):
        ask(saver, tid, Model(), new=True)


@pytest.mark.parametrize("change, field", [
    (dict(scenario=SimpleNamespace(name="s1", documents=SCENARIO.documents[:2], context=make_context())), "documents"),
    (dict(scenario=SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context(company="Other"))),
     "context"),
    (dict(scenario=SimpleNamespace(name="s2", documents=SCENARIO.documents, context=make_context())), "scenario"),
    (dict(config=ThreadConfig(top_k=3)), "retrieval"),
    (dict(config=ThreadConfig(agent=AgentConfig(max_searches=2))), "agent"),
    (dict(settings=Settings(model="claude-other")), "model"),
])
def test_continuing_with_changed_inputs_is_refused(index, saver, tid, change, field):
    ask(saver, tid, answered(), new=True)
    model = Model()
    with pytest.raises(IncompatibleThreadError, match=f"\\({field} changed\\)"):
        ask(saver, tid, model, **change)
    assert model.requests == [] and thread_info(saver, tid).turns == 1


def test_a_changed_state_format_is_refused(index, saver, tid, monkeypatch):
    ask(saver, tid, answered(), new=True)
    monkeypatch.setattr(conversation, "STATE_FORMAT", "ledgerwizard.conversation/2")
    with pytest.raises(IncompatibleThreadError, match="state_format"):
        ask(saver, tid, Model())


def test_a_failed_preflight_records_nothing(index, saver, tid, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("index out of date")

    monkeypatch.setattr(agentic, "preflight", broken)
    model = Model()
    turn = ask(saver, tid, model, new=True)
    assert (turn.status, turn.result.outcome, turn.checkpoint_id, model.requests) == (
        "failed", "retrieval_failed", "", [])
    with pytest.raises(ThreadNotFoundError):
        thread_info(saver, tid)


def test_retrieval_failures_end_the_turn_as_failed(index, saver, tid):
    index.results = {"NW-118 due": RuntimeError("qdrant down")}
    turn = ask(saver, tid, Model(message(search("NW-118 due"))), new=True, review=True)
    assert (turn.status, turn.result.outcome, turn.review) == ("failed", "retrieval_failed", None)


def test_the_reranker_must_match_the_thread_configuration(index, saver, tid):
    with pytest.raises(ValueError, match="reranker"):
        ask(saver, tid, Model(), new=True, reranker=SimpleNamespace(model_name="R"))
    turn = ask(saver, tid, answered(), new=True, reranker=SimpleNamespace(model_name="R"),
               config=ThreadConfig(reranker="R"))
    assert turn.result.reranked and index.calls[0].reranker.model_name == "R"


def test_the_recursion_backstop_ends_the_turn_through_finalize(index, saver, tid):
    index.results = {"NW-118 due": [INV]}
    turn = ask(saver, tid, answered(), new=True, review=True, recursion_limit=3)
    assert (turn.status, turn.result.termination, turn.result.outcome) == ("failed", "recursion_limit",
                                                                            "generation_failed")
    assert nodes(turn)[-3:] == ["recursion_limit", "finalize", "publish"]
    assert thread_info(saver, tid).status == "failed"


class FailingSaver(InMemorySaver):
    """A checkpointer whose writes start failing (e.g. a locked or full disk)."""

    def __init__(self, fail_after):
        super().__init__(serde=strict_serde())
        self.fail_after, self.puts, self.fail_reads = fail_after, 0, False

    def put(self, *args, **kw):
        self.puts += 1
        if self.puts > self.fail_after:
            raise sqlite3.OperationalError("database is locked")
        return super().put(*args, **kw)

    def get_tuple(self, config):
        if self.fail_reads:
            raise sqlite3.OperationalError("disk I/O error")
        return super().get_tuple(config)


def test_checkpoint_store_failures_are_reported_and_block_the_thread(index, tid):
    index.results = {"NW-118 due": [INV]}
    store = FailingSaver(fail_after=3)
    with pytest.raises(CheckpointStoreError, match="database is locked"):
        ask(store, tid, answered(), new=True)
    assert thread_info(store, tid).status == "interrupted"
    store.fail_after = 10**6
    with pytest.raises(ConversationError, match="did not finish"):
        ask(store, tid, Model())
    store.fail_reads = True
    with pytest.raises(CheckpointStoreError, match="disk I/O error"):
        thread_info(store, tid)


# ------------------------------------------------------------------------------------- human review


def paused(index, saver, tid, model=None):
    index.results = {"NW-118 due": [INV]}
    model = model or answered()
    turn = ask(saver, tid, model, new=True, review=True)
    assert (turn.status, turn.published, turn.history) == ("paused", False, [])
    return turn, model


def test_review_pauses_with_everything_the_reviewer_needs(index, saver, tid):
    turn, _ = paused(index, saver, tid)
    review = turn.review
    assert (review["thread_id"], review["turn"], review["question"]) == (tid, 1, QUESTION)
    assert review["candidate"] == {"status": "answered", "answer": "EUR 800.00",
                                   "citations": [{"chunk_id": INV.hit.chunk_id, "quote": "Total due: EUR 800.00"}]}
    assert (review["verdict"]["outcome"], review["verdict"]["citation_state"]) == ("answered", "verified")
    assert review["verdict"]["citations"][0]["verified"] is True
    assert [(e["chunk_id"], e["text"]) for e in review["excerpts"]] == [(INV.hit.chunk_id, INV.hit.text)]
    assert [(s["query"], s["status"]) for s in review["searches"]] == [("NW-118 due", "retrieved")]
    assert review["usage"]["llm_calls"] == 2 and len(review["review_id"]) == 16
    assert nodes(turn)[-2:] == ["finalize", "__interrupt__"] and turn.result.answer.answer == "EUR 800.00"
    info = thread_info(saver, tid)
    assert (info.status, info.review, info.checkpoint_id, info.log) == ("paused", review, turn.checkpoint_id, [])
    with pytest.raises(ConversationError, match="awaiting a human decision"):
        ask(saver, tid, Model())


def test_approval_publishes_once_without_model_calls_or_searches(index, saver, tid):
    turn, model = paused(index, saver, tid)
    requests, searches = len(model.requests), len(index.calls)
    approved = decide(saver, turn)
    assert (approved.status, approved.published, approved.turn) == ("approved", True, 1)
    assert (len(model.requests), len(index.calls)) == (requests, searches)  # no new model call or retrieval
    assert nodes(approved) == ["human_review", "publish"]
    r = approved.result
    assert (r.llm_calls, r.tool_calls, r.citation_state, r.answer) == (2, 2, "verified", turn.result.answer)
    assert approved.history == [{"turn": 1, "question": QUESTION, "answer": "EUR 800.00"}]
    with pytest.raises(ReviewConflictError, match="no review is pending"):
        decide(saver, turn, checkpoint=approved.checkpoint_id)  # a repeated approval cannot publish again
    info = thread_info(saver, tid)
    assert len(info.memory) == 1 and [(r["status"], r["reviewed"]) for r in info.log] == [("approved", True)]


def test_rejection_withholds_the_answer_and_records_the_reason(index, saver, tid):
    turn, _ = paused(index, saver, tid)
    rejected = decide(saver, turn, "reject", reason="wrong invoice")
    assert (rejected.status, rejected.published, rejected.history) == ("rejected", False, [])
    assert thread_info(saver, tid).log[0] | {"question": ""} == {
        "turn": 1, "question": "", "status": "rejected", "outcome": "answered", "citation_state": "verified",
        "reviewed": True, "reason": "wrong invoice"}
    index.results["NW-118 bank"] = [STMT]
    nxt = ask(saver, tid, Model(message(search("NW-118 bank")), message(answer(cites=[CITE_STMT]))), "Paid?")
    assert (nxt.turn, nxt.status, nxt.result.llm_calls) == (2, "completed", 2)  # a new turn: fresh budgets


@pytest.mark.parametrize("changes, message_part", [
    (dict(verdict="maybe"), "invalid decision"),
    (dict(reason="x" * 501), "invalid decision"),
    (dict(review_id="0" * 16), "different conversation, turn or review"),
    (dict(turn=2), "different conversation, turn or review"),
    (dict(thread_id="f" * 32), "different conversation, turn or review"),
])
def test_invalid_or_mismatched_decisions_are_refused(index, saver, tid, changes, message_part):
    turn, _ = paused(index, saver, tid)
    verdict = changes.pop("verdict", "approve")
    with pytest.raises(ReviewConflictError, match=message_part):
        decide(saver, turn, verdict, **changes)
    assert thread_info(saver, tid).status == "paused"


def test_stale_missing_and_incompatible_decisions_are_refused(index, saver, tid):
    turn, _ = paused(index, saver, tid)
    with pytest.raises(ReviewConflictError, match="stale decision"):
        decide(saver, turn, checkpoint="1f0-old")
    with pytest.raises(IncompatibleThreadError, match="retrieval"):
        decide(saver, turn, config=ThreadConfig(candidates=10))
    with pytest.raises(ThreadNotFoundError):
        decide_review(saver, new_thread_id(), SC, CFG, decision(turn), checkpoint_id=turn.checkpoint_id,
                      settings=Settings())
    assert decide(saver, turn).status == "approved"


def test_the_review_node_itself_refuses_a_foreign_decision(index, saver, tid):
    turn, _ = paused(index, saver, tid)
    graph = build_conversation_graph(saver)
    with pytest.raises(ReviewConflictError):
        graph.invoke(Command(resume=decision(turn, review_id="1" * 16)), {"configurable": {"thread_id": tid}})
    assert thread_info(saver, tid).status == "paused"


def test_resumed_services_refuse_model_calls_and_retrieval():
    with pytest.raises(ConversationError, match="no model call"):
        conversation._no_model_call({})
    with pytest.raises(ConversationError, match="no retrieval"):
        conversation._no_search("q", None)


def test_only_a_publishable_verdict_can_be_published_or_approved():
    assert not publishable(None) and not publishable({"outcome": "answered", "citation_state": "failed"})
    assert publishable({"outcome": "insufficient_evidence", "citation_state": "no_citations"})
    state = {"verdict": {"outcome": "limit_reached", "citation_state": "not_applicable"}, "turn": 1, "question": "q",
             "review": {"decision": "approve", "reason": ""}, "history": [], "turns": [], "answer": None}
    assert publish(state)["turn_status"] == "failed"


# ------------------------------------------------------------------------------------- persistence and threads


def test_sqlite_round_trip_restores_state_messages_and_a_pending_review(index, tmp_path, tid):
    db = tmp_path / "deep" / "conversations.sqlite"
    with open_store(db) as store:
        turn, model = paused(index, store, tid)
        before = build_conversation_graph(store).get_state({"configurable": {"thread_id": tid}})
        conn = store.conn
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("select 1")  # the connection is closed when the store context ends
    with open_store(db) as store:  # a new connection, graph and services
        after = build_conversation_graph(store).get_state({"configurable": {"thread_id": tid}})
        assert after.values == before.values and after.config == before.config
        assert [(type(m).__name__, m.id) for m in after.values["messages"]] == [
            (type(m).__name__, m.id) for m in before.values["messages"]]
        assert [type(m).__name__ for m in after.values["messages"]] == [
            "HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
        assert after.interrupts[0].value == turn.review and thread_info(store, tid).checkpoints > 5
        approved = decide(store, turn)
    assert approved.status == "approved" and len(model.requests) == 2


def test_threads_are_listed_per_scenario_and_deleted_with_their_checkpoints(index, saver):
    a, b = new_thread_id(), new_thread_id()
    index.results = {"NW-118 due": [INV]}
    ask(saver, a, answered(), new=True)
    ask(saver, b, answered(), new=True, scenario=SimpleNamespace(name="s2", documents=SCENARIO.documents,
                                                                  context=make_context()))
    saver.put({"configurable": {"thread_id": "not-ours", "checkpoint_ns": ""}}, empty_checkpoint(), {}, {})
    assert [t.thread_id for t in list_threads(saver)] == [b, a]  # newest first; foreign ids skipped
    assert [(t.thread_id, t.scenario) for t in list_threads(saver, "s1")] == [(a, "s1")]
    delete_thread(saver, a)
    assert [t.thread_id for t in list_threads(saver)] == [b] and not list(saver.list({"configurable": {"thread_id": a}}))
    with pytest.raises(ThreadNotFoundError):
        delete_thread(saver, a)


def test_the_database_lives_outside_the_repository_unless_configured(monkeypatch, tmp_path):
    monkeypatch.delenv(conversation.DB_ENV, raising=False)
    monkeypatch.setattr(conversation.Path, "home", lambda: tmp_path)
    assert default_db_path() == tmp_path / ".ledgerwizard" / "memory" / "conversations.sqlite"
    monkeypatch.setenv(conversation.DB_ENV, str(tmp_path / "x.sqlite"))
    assert default_db_path() == tmp_path / "x.sqlite"
    with open_store() as store:
        assert list(store.list(None)) == []
    assert (tmp_path / "x.sqlite").exists()


# ------------------------------------------------------------------------------------- MCP lifecycle


def test_an_mcp_connection_is_closed_when_a_turn_pauses_and_not_needed_to_resume(env, saver, tid):  # noqa: F811
    scenario = SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS, context=make_context())
    config = ThreadConfig(top_k=3, candidates=10, reranker="R")
    model = Model(message(search("total due")), message(answer(cites=[(env.hits[0].hit.chunk_id, DOCS[0].text[:20])])))
    with McpRetrieval(env.server, scenario, CONFIG) as backend:
        turn = ask_in_thread(saver, tid, None, None, scenario, "What is due?", config, new=True, review=True,
                             settings=Settings(), model_client=model, retrieval_backend=backend)
    assert (turn.status, turn.result.retrieval_backend, len(env.calls)) == ("paused", "mcp (stdio)", 1)
    assert turn.result.reranked and [c["query"] for c in turn.result.backend_calls] == ["total due"]
    with pytest.raises(Exception):
        backend.search("again", None)  # the connection ended with the invocation
    approved = decide_review(saver, tid, scenario, config, decision(turn), checkpoint_id=turn.checkpoint_id,
                             settings=Settings())
    assert (approved.status, approved.result.retrieval_backend, len(env.calls)) == ("approved", "local", 1)


def test_thread_config_is_hashable_configuration_only():
    assert dataclasses.is_dataclass(CFG) and hash(CFG) == hash(ThreadConfig())
