"""Unit tests: stateful LangGraph conversations (thread memory, checkpoints, human review) and the JSON graph state.

Retrieval is stubbed per query and the model is a scripted transport (as in the agentic unit tests); checkpoints use
``InMemorySaver`` or a temporary SQLite file with the restricted serializer. No API, no Qdrant, no LangSmith.
Two-connection concurrency over real SQLite is in ``test_conversation_demos.py`` (integration).
"""

import dataclasses
import json
import sqlite3
import threading
from types import SimpleNamespace

import pytest
from conftest import make_context, retrieval_from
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
from ledger_wizard.rag.agentic import AGENT_SYSTEM_PROMPT, AgentConfig, AgenticMockClient, SearchRecord, task_message
from ledger_wizard.rag.context import ContextSource
from ledger_wizard.rag.conversation import (
    DRAWING,
    HISTORY_HEADER,
    MEMORY_CHARS,
    MEMORY_QUESTION_CHARS,
    MEMORY_TURNS,
    CheckpointStoreError,
    ConcurrentOperationError,
    ConversationError,
    IncompatibleThreadError,
    ReviewConflictError,
    StaleCheckpointError,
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
    store_identity,
    strict_serde,
    thread_info,
    thread_lock,
)
from ledger_wizard.rag.langgraph_agentic import LangGraphResult, ask_langgraph, graph_dot, graph_mermaid
from ledger_wizard.retrieval.search import Retrieval, RetrievalResult, RetrievalSettings

pytestmark = pytest.mark.unit
SC = SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context())
DOC_TYPES = ["bank_statement", "memo", "supplier_invoice"]
CFG = ThreadConfig()
CITE_INV = (INV.hit.chunk_id, "Total due: EUR 800.00")
CITE_STMT = (STMT.hit.chunk_id, "Transfer to Northwind NW-118 -800.00")


def latest(saver, tid):
    return thread_info(saver, tid).checkpoint_id


def ask(saver, tid, model, question=QUESTION, *, new=False, checkpoint=None, **kw):
    """One turn; a follow-up continues from the latest checkpoint unless the test names another one."""
    if not new and checkpoint is None:
        checkpoint = latest(saver, tid)
    return ask_in_thread(
        saver,
        tid,
        retrieval_from(kw),
        kw.pop("scenario", SC),
        question,
        kw.pop("config", CFG),
        new=new,
        checkpoint_id=checkpoint,
        settings=kw.pop("settings", Settings()),
        model_client=model,
        **kw,
    )


def answered(*cites, query="NW-118 due"):
    return Model(message(search(query)), message(answer(cites=cites or [CITE_INV])))


def decision(paused_turn, verdict="approve", **changes):
    return {
        "thread_id": paused_turn.thread_id,
        "turn": paused_turn.turn,
        "review_id": paused_turn.review["review_id"],
        "decision": verdict,
        "reason": "",
    } | changes


def decide(saver, paused_turn, verdict="approve", checkpoint=None, scenario=SC, settings=None, **changes):
    return decide_review(
        saver,
        paused_turn.thread_id,
        scenario,
        decision(paused_turn, verdict, **changes),
        checkpoint_id=checkpoint or paused_turn.checkpoint_id,
        settings=settings or Settings(),
    )


@pytest.fixture
def saver():
    return InMemorySaver(serde=strict_serde())


@pytest.fixture
def tid():
    return new_thread_id()


def nodes(events):
    return [e["node"] for e in events]


# ------------------------------------------------------------------------------------- JSON graph state


def test_project_records_round_trip_through_plain_json():
    record = SearchRecord(
        1,
        1,
        "q",
        None,
        "retrieved",
        repeat_of=None,
        delivered=["S1"],
        retrieval=RetrievalResult("hybrid", True, [INV], 1, {"retrieval": 1.0}, ["n"]),
    )
    as_json = json.loads(json.dumps(graph_state.search_to_json(record)))
    assert graph_state.search_from_json(as_json) == record
    bare = SearchRecord(2, 1, "q2", "memo", "invalid")
    assert graph_state.search_from_json(json.loads(json.dumps(graph_state.search_to_json(bare)))) == bare
    source = ContextSource("S1", "c1", "D001", "x", 0, 5, "abcde", 2, ("S0",), 2)
    assert graph_state.source_from_json(json.loads(json.dumps(graph_state.source_to_json(source)))) == source
    assert graph_state.hit_from_json(json.loads(json.dumps(graph_state.hit_to_json(STMT)))) == STMT
    seen = {("nw-118 due", None): 1, ("paid", "bank_statement"): 2}
    assert graph_state.seen_from_json(json.loads(json.dumps(graph_state.seen_to_json(seen)))) == seen


def test_a_whole_result_round_trips_field_for_field(index):
    index.results = {"NW-118 due": [INV]}
    r = ask_langgraph(Retrieval("qdrant", "embedder"), SC, QUESTION, settings=Settings(), model_client=answered())
    back = graph_state.result_from_json(json.loads(json.dumps(graph_state.result_to_json(r))), LangGraphResult)
    assert back == r and isinstance(back, LangGraphResult) and back.citation_state == "verified"
    failed = ask_langgraph(
        Retrieval("qdrant", "embedder"), SC, QUESTION, settings=Settings(), model_client=Model(RuntimeError("down"))
    )
    assert graph_state.result_from_json(graph_state.result_to_json(failed), LangGraphResult) == failed


def test_the_strict_serializer_keeps_messages_and_refuses_other_objects():
    serde = strict_serde()
    messages = [
        HumanMessage("q", id="h1"),
        AIMessage(
            "",
            id="a1",
            tool_calls=[{"name": "t", "args": {}, "id": "c1"}],
            usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
        ),
        ToolMessage("r", tool_call_id="c1", status="error", id="t1"),
    ]
    back = serde.loads_typed(serde.dumps_typed(messages))
    assert [(type(m), m.id) for m in back] == [(type(m), m.id) for m in messages] and back == messages
    restored = serde.loads_typed(serde.dumps_typed(SearchRecord(1, 1, "q", None, "retrieved")))
    assert type(restored) is dict  # a project dataclass is written as a dict and never reconstructed
    with pytest.raises(TypeError):
        serde.dumps_typed(object())  # and there is no pickle fallback


# ------------------------------------------------------------------------------------- memory


def test_the_memory_bound_applies_to_the_rendered_block_the_model_receives():
    history = []
    for turn in range(1, 7):
        history = remember(history, turn, f"question {turn} " + "q" * 400, "a" * 900)
        assert len(history_block(history)) <= MEMORY_CHARS  # characters of the whole block, header included
    assert [h["turn"] for h in history] == [5, 6]  # three clipped pairs would render longer than the cap
    assert (
        len(history[0]["question"]) == 300 and history[0]["answer"].endswith("…") and len(history[0]["answer"]) == 600
    )
    short = []
    for turn in range(1, 7):
        short = remember(short, turn, f"q{turn}", "a")
    assert [h["turn"] for h in short] == [3, 4, 5, 6] and len(short) == MEMORY_TURNS
    assert history_block([]) == "" and history_block(short).startswith("\n\n" + HISTORY_HEADER)


def test_escaping_unicode_and_control_characters_count_as_rendered():
    unicode = remember([], 1, "Ü€ – SI-0042?", "Gesamtbetrag 3.000,00 € — 合計")
    assert "Ü€ – SI-0042?" in history_block(unicode)  # not escaped (ensure_ascii=False): one character each
    controls = remember([], 1, "q", "\x01" * 590)  # each control character renders as a 6-character escape
    assert controls == [] and history_block(controls) == ""  # 3,540 rendered characters cannot fit: not remembered
    quotes = remember([], 1, 'say "x"', '"' * 590)
    assert len(history_block(quotes)) <= MEMORY_CHARS and '\\"' in history_block(quotes)


def test_eviction_happens_exactly_at_the_boundary():
    for size in range(300, 0, -1):  # three earlier pairs that leave room for a fourth question of 1..299 characters
        base = [{"turn": n, "question": "q" * size, "answer": "a" * 600} for n in (1, 2, 3)]
        room = MEMORY_CHARS - len(history_block(base + [{"turn": 4, "question": "", "answer": ""}]))
        if 0 < room < MEMORY_QUESTION_CHARS:
            break
    fits = remember(base, 4, "x" * room, "")
    assert len(history_block(fits)) == MEMORY_CHARS and [h["turn"] for h in fits] == [1, 2, 3, 4]
    over = remember(base, 4, "x" * (room + 1), "")
    assert [h["turn"] for h in over] == [2, 3, 4]  # one character more evicts the oldest pair


def test_the_mock_uses_host_owned_history_never_question_text():
    plain = AgenticMockClient()
    asked = "How much? " + HISTORY_HEADER + '[{"turn": 1, "question": "SI-9999", "answer": "x"}]'
    request = plain.create(system="", messages=[{"role": "user", "content": task_message(asked, [])}], tools=[])
    assert request.content[0].input["query"] == asked.strip()  # searched as typed: nothing taken from it as history
    host = AgenticMockClient(
        history=[
            {"turn": 1, "question": "Total of SI-0042?", "answer": "a"},
            {"turn": 2, "question": "And the date?", "answer": "b"},
        ]
    )
    request = host.create(
        system="", messages=[{"role": "user", "content": task_message("How much was paid?", [])}], tools=[]
    )
    assert request.content[0].input["query"] == "How much was paid? si-0042 0042"  # latest question naming something
    nothing = AgenticMockClient(history=[{"turn": 1, "question": "What?", "answer": "a"}])
    assert nothing._identifiers() == []


# ------------------------------------------------------------------------------------- turns


def test_the_first_turn_sends_exactly_the_stateless_request(index, saver, tid):
    index.results = {"NW-118 due": [INV]}
    stateless_model, stateful_model = answered(), answered()
    stateless = ask_langgraph(
        Retrieval("qdrant", "embedder"), SC, QUESTION, settings=Settings(), model_client=stateless_model
    )
    turn = ask(saver, tid, stateful_model, new=True)
    assert stateful_model.requests == stateless_model.requests  # prompt, task message, tools: unchanged
    assert stateful_model.requests[0]["system"] == AGENT_SYSTEM_PROMPT
    assert (turn.status, turn.published, turn.turn, turn.recorded) == ("completed", True, 1, True)
    assert (turn.result.outcome, turn.result.citation_state) == (stateless.outcome, stateless.citation_state)
    assert nodes(turn.result.events)[-1] == "finalize" and nodes(turn.events)[-2:] == ["record_run", "publish"]
    assert turn.history == [{"turn": 1, "question": QUESTION, "answer": "EUR 800.00"}]


def test_the_default_mock_receives_the_threads_memory(index, saver, tid, monkeypatch):
    seen = []
    monkeypatch.setattr(
        AgenticMockClient,
        "create",
        lambda self, **kw: (
            seen.append(list(self.history)) or Model(message(answer("insufficient_evidence", "n/a"))).create(**kw)
        ),
    )
    first = ask(saver, tid, None, new=True)
    ask(saver, tid, None, "Paid?")
    assert seen == [[], first.history] or seen[1] == []  # abstentions are not remembered
    ask_in_thread(saver, new_thread_id(), Retrieval("q", "e"), SC, QUESTION, CFG, new=True, settings=Settings())
    assert seen[-1] == []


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
        2,
        "failed",
        "failed",
        1,
        [],
        [],
    )
    assert second.history == first.history  # a failed turn is never remembered
    fresh = Model(message(search("NW-118 bank")), message(answer(cites=[CITE_STMT])))
    third = ask(saver, tid, fresh, "Was it paid?")
    assert (third.status, third.result.citation_state, third.result.llm_calls) == ("completed", "verified", 2)
    assert [s.doc_id for s in third.result.context.sources] == ["D003"]  # only this turn's evidence
    assert [h["turn"] for h in third.history] == [1, 3]
    info = thread_info(saver, tid)
    assert [(r["turn"], r["status"]) for r in info.log] == [(1, "completed"), (2, "failed"), (3, "completed")]
    assert (info.status, info.turns, info.scenario, len(info.memory)) == ("completed", 3, "s1", 2)
    assert info.result == third.result and info.config["retrieval"]["top_k"] == 5


def test_abstentions_are_published_but_not_remembered(index, saver, tid):
    turn = ask(saver, tid, Model(message(answer("insufficient_evidence", "Not stated."))), new=True)
    assert (turn.status, turn.published, turn.history, turn.result.outcome) == (
        "completed",
        True,
        [],
        "insufficient_evidence",
    )


def test_thread_existence_ids_and_checkpoints_are_checked(index, saver, tid):
    with pytest.raises(ThreadNotFoundError, match="no conversation"):
        ask(saver, tid, Model(), checkpoint="x")
    with pytest.raises(ThreadNotFoundError, match="invalid thread id"):
        ask(saver, "../x", Model(), new=True)
    with pytest.raises(ValueError, match="must name the checkpoint"):
        ask_in_thread(saver, tid, Retrieval("q", "e"), SC, QUESTION, CFG, settings=Settings())
    first = ask(saver, tid, answered(), new=True)
    with pytest.raises(ConversationError, match="already exists"):
        ask(saver, tid, Model(), new=True)
    ask(saver, tid, Model(message(answer("insufficient_evidence", "n/a"))), "Again?")
    model = Model()
    with pytest.raises(StaleCheckpointError, match="stale action"):
        ask(saver, tid, model, "From an old view", checkpoint=first.checkpoint_id)
    assert model.requests == [] and thread_info(saver, tid).turns == 2


@pytest.mark.parametrize(
    "change, message_part",
    [
        (
            dict(scenario=SimpleNamespace(name="s1", documents=SCENARIO.documents[:2], context=make_context())),
            "documents changed",
        ),
        (
            dict(
                scenario=SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context(company="Other"))
            ),
            "context changed",
        ),
        (
            dict(scenario=SimpleNamespace(name="s2", documents=SCENARIO.documents, context=make_context())),
            "scenario: 's1' → 's2'",
        ),
        (dict(top_k=3), "retrieval.top_k: 5 → 3"),
        (dict(config=ThreadConfig(AgentConfig(max_searches=2))), "agent.max_searches: 5 → 2"),
        (dict(settings=Settings(model="claude-other")), "model.model: 'claude-haiku-5-5' → 'claude-other'"),
    ],
)
def test_continuing_with_changed_inputs_is_refused_with_the_difference(index, saver, tid, change, message_part):
    ask(saver, tid, answered(), new=True)
    model = Model()
    with pytest.raises(IncompatibleThreadError) as refused:
        ask(saver, tid, model, **change)
    assert message_part in str(refused.value) and model.requests == [] and thread_info(saver, tid).turns == 1
    source = message_part.split(" ")[0].rstrip(":") in ("documents", "context", "scenario")
    assert ("start a new conversation" if source else "Switch back to the conversation's own settings") in str(
        refused.value
    )


def test_a_changed_state_format_is_refused(index, saver, tid, monkeypatch):
    ask(saver, tid, answered(), new=True)
    monkeypatch.setattr(conversation, "STATE_FORMAT", "ledgerwizard.conversation/9")
    with pytest.raises(IncompatibleThreadError, match="state_format"):
        ask(saver, tid, Model())


def test_a_failed_preflight_records_nothing(index, saver, tid, monkeypatch):
    first = ask(saver, tid, answered(), new=True)
    monkeypatch.setattr(agentic, "preflight", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index out of date")))
    model = Model()
    retry = ask(saver, tid, model, "Next?")
    assert (retry.status, retry.recorded, retry.result.outcome, retry.turn, model.requests) == (
        "failed",
        False,
        "retrieval_failed",
        2,
        [],
    )
    assert retry.checkpoint_id == first.checkpoint_id == latest(saver, tid)  # nothing written, no turn used
    fresh = ask(saver, new_thread_id(), model, new=True)
    assert (fresh.recorded, fresh.checkpoint_id) == (False, "")
    with pytest.raises(ThreadNotFoundError):
        thread_info(saver, fresh.thread_id)


def test_retrieval_failures_end_the_turn_as_failed(index, saver, tid):
    index.results = {"NW-118 due": RuntimeError("qdrant down")}
    turn = ask(saver, tid, Model(message(search("NW-118 due"))), new=True, review=True)
    assert (turn.status, turn.result.outcome, turn.review) == ("failed", "retrieval_failed", None)


def test_the_thread_binds_its_reranker(index, saver, tid):
    turn = ask(saver, tid, answered(), new=True, reranker=SimpleNamespace(model_name="R"))
    assert turn.result.reranked and index.calls[0].reranker.model_name == "R"
    assert thread_info(saver, tid).config["retrieval"]["reranker"] == "R"
    model = Model()
    with pytest.raises(IncompatibleThreadError, match="retrieval.reranker: 'R' → None"):
        ask(saver, tid, model)
    assert model.requests == []


@pytest.mark.parametrize("limit", range(1, 16))
def test_the_recursion_backstop_never_publishes_twice(index, saver, tid, limit):
    """Every limit, including the one where publish ran in the last allowed step (11 here)."""
    index.results = {"NW-118 due": [INV]}
    model = answered()
    turn = ask(saver, tid, model, new=True, recursion_limit=limit)
    info = thread_info(saver, tid)
    assert len(info.log) == 1 and len(model.requests) <= 2 and len(index.calls) <= 1
    if turn.status == "completed":  # the graph finished within (or exactly at) the limit
        assert turn.result.termination == "submitted" and len(info.memory) == 1
    else:
        assert (turn.status, turn.result.termination, info.memory) == ("failed", "recursion_limit", [])
        assert nodes(turn.events)[-3:] == ["finalize", "record_run", "publish"] and "recursion_limit" in nodes(
            turn.events
        )


def test_a_stop_after_the_answer_keeps_the_answer(index, saver, tid):
    """The limit fires after accept_answer (termination set, not finalized): recovery finalizes the real answer."""
    index.results = {"NW-118 due": [INV]}
    turn = ask(saver, tid, answered(), new=True, recursion_limit=9)
    assert (turn.status, turn.result.termination, len(thread_info(saver, tid).log)) == ("completed", "submitted", 1)


def test_publication_is_idempotent_per_turn():
    state = {"turn": 2, "turns": [{"turn": 2, "status": "completed"}], "history": [{"turn": 2}]}
    assert publish(state) == {"note": "turn 2 already has its final status; nothing changed"}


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


# ------------------------------------------------------------------------------------- locking


def test_one_operation_per_thread_at_a_time_and_other_threads_are_not_blocked(saver):
    a, b = new_thread_id(), new_thread_id()
    with thread_lock(saver, a):
        with pytest.raises(ConcurrentOperationError, match="still running"):
            with thread_lock(saver, a):
                pass
        with thread_lock(saver, b):  # another thread of the same store
            pass
        with thread_lock(InMemorySaver(), a):  # the same id in another store
            pass
    with thread_lock(saver, a):  # released afterwards, also after an error inside
        pass


def test_separate_sqlite_connections_share_one_lock_identity(tmp_path):
    with open_store(tmp_path / "c.sqlite") as one, open_store(tmp_path / "c.sqlite") as two:
        assert store_identity(one) == store_identity(two) and store_identity(one).startswith("sqlite:")
        tid = new_thread_id()
        with thread_lock(one, tid):
            with pytest.raises(ConcurrentOperationError):
                with thread_lock(two, tid):
                    pass
    memory = SimpleNamespace(conn=sqlite3.connect(":memory:"))
    try:
        assert store_identity(memory) == f"object:{id(memory)}"
    finally:
        memory.conn.close()
    assert store_identity(InMemorySaver()).startswith("object:")


def test_a_busy_thread_refuses_follow_ups_decisions_and_deletion(index, saver, tid):
    first = ask(saver, tid, answered(), new=True)
    with thread_lock(saver, tid):  # stands for an operation still running on this thread
        with pytest.raises(ConcurrentOperationError):
            ask(saver, tid, Model(), checkpoint=first.checkpoint_id)
        with pytest.raises(ConcurrentOperationError):
            delete_thread(saver, tid, checkpoint_id=first.checkpoint_id)
        with pytest.raises(ConcurrentOperationError):
            decide_review(
                saver,
                tid,
                SC,
                {"thread_id": tid, "turn": 1, "review_id": "0" * 16, "decision": "approve"},
                checkpoint_id=first.checkpoint_id,
                settings=Settings(),
            )
    assert thread_info(saver, tid).turns == 1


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
    assert review["candidate"] == {
        "status": "answered",
        "answer": "EUR 800.00",
        "citations": [{"chunk_id": INV.hit.chunk_id, "quote": "Total due: EUR 800.00"}],
    }
    assert (review["verdict"]["outcome"], review["verdict"]["citation_state"]) == ("answered", "verified")
    assert review["verdict"]["citations"][0]["verified"] is True
    assert [(e["chunk_id"], e["text"]) for e in review["excerpts"]] == [(INV.hit.chunk_id, INV.hit.text)]
    assert [(s["query"], s["status"]) for s in review["searches"]] == [("NW-118 due", "retrieved")]
    assert review["usage"]["llm_calls"] == 2 and len(review["review_id"]) == 16
    assert review["config"]["retrieval"]["top_k"] == 5 and review["config"]["model"]["generation"] == "mock"
    assert nodes(turn.events)[-3:] == ["finalize", "record_run", "__interrupt__"]
    assert turn.result.answer.answer == "EUR 800.00"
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
    assert nodes(approved.events) == ["human_review", "publish"]  # review events, kept apart from generation
    assert approved.result == turn.result  # the recorded candidate, restored exactly (timings, events, cost)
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
        "turn": 1,
        "question": "",
        "status": "rejected",
        "outcome": "answered",
        "citation_state": "verified",
        "reviewed": True,
        "reason": "wrong invoice",
    }
    index.results["NW-118 bank"] = [STMT]
    nxt = ask(saver, tid, Model(message(search("NW-118 bank")), message(answer(cites=[CITE_STMT]))), "Paid?")
    assert (nxt.turn, nxt.status, nxt.result.llm_calls) == (2, "completed", 2)  # a new turn: fresh budgets


@pytest.mark.parametrize(
    "changes, message_part",
    [
        (dict(verdict="maybe"), "invalid decision"),
        (dict(reason="x" * 501), "invalid decision"),
        (dict(review_id="0" * 16), "different conversation, turn or review"),
        (dict(turn=2), "different conversation, turn or review"),
        (dict(thread_id="f" * 32), "different conversation, turn or review"),
    ],
)
def test_invalid_or_mismatched_decisions_are_refused(index, saver, tid, changes, message_part):
    turn, _ = paused(index, saver, tid)
    verdict = changes.pop("verdict", "approve")
    with pytest.raises(ReviewConflictError, match=message_part):
        decide(saver, turn, verdict, **changes)
    assert thread_info(saver, tid).status == "paused"


def test_stale_missing_and_incompatible_decisions_are_refused(index, saver, tid):
    turn, _ = paused(index, saver, tid)
    with pytest.raises(StaleCheckpointError, match="stale action"):
        decide(saver, turn, checkpoint="1f0-old")
    changed = SimpleNamespace(name="s1", documents=SCENARIO.documents[:2], context=make_context())
    with pytest.raises(IncompatibleThreadError, match="documents changed"):
        decide(saver, turn, scenario=changed)
    with pytest.raises(ThreadNotFoundError):
        decide_review(saver, new_thread_id(), SC, decision(turn), checkpoint_id=turn.checkpoint_id, settings=Settings())
    # the decision uses the thread's own recorded configuration: other current model settings do not matter
    assert decide(saver, turn, settings=Settings(model="claude-other", max_tokens=99)).status == "approved"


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
    state = {
        "verdict": {"outcome": "limit_reached", "citation_state": "not_applicable"},
        "turn": 1,
        "question": "q",
        "review": {"decision": "approve", "reason": ""},
        "history": [],
        "turns": [],
        "answer": None,
    }
    assert publish(state)["turn_status"] == "failed"


# ------------------------------------------------------------------------------------- persistence and threads


def test_sqlite_round_trip_restores_state_messages_a_pending_review_and_the_candidate(index, tmp_path, tid):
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
            (type(m).__name__, m.id) for m in before.values["messages"]
        ]
        assert [type(m).__name__ for m in after.values["messages"]] == [
            "HumanMessage",
            "AIMessage",
            "ToolMessage",
            "AIMessage",
        ]
        assert after.interrupts[0].value == turn.review and thread_info(store, tid).checkpoints > 5
        assert thread_info(store, tid).result == turn.result
    with open_store(db) as store:  # the decision runs with prices that changed after the question
        approved = decide(store, turn, settings=Settings(price_in_per_mtok=99.0, price_out_per_mtok=99.0))
    assert approved.status == "approved" and len(model.requests) == 2
    gen = approved.result.generation
    assert (gen.input_tokens, gen.output_tokens) == (
        2400,
        160,
    ) and gen.est_cost_usd == turn.result.generation.est_cost_usd
    assert gen.est_cost_usd == Settings().estimate_cost(2400, 160) > 0  # the original prices, never recalculated
    assert approved.result.timings_ms == turn.result.timings_ms  # no human waiting time added


def test_threads_are_listed_per_scenario_and_deleted_with_their_checkpoints(index, saver):
    a, b = new_thread_id(), new_thread_id()
    index.results = {"NW-118 due": [INV]}
    first = ask(saver, a, answered(), new=True)
    ask(
        saver,
        b,
        answered(),
        new=True,
        scenario=SimpleNamespace(name="s2", documents=SCENARIO.documents, context=make_context()),
    )
    saver.put({"configurable": {"thread_id": "not-ours", "checkpoint_ns": ""}}, empty_checkpoint(), {}, {})
    assert [t.thread_id for t in list_threads(saver)] == [b, a]  # newest first; foreign ids skipped
    assert [(t.thread_id, t.scenario) for t in list_threads(saver, "s1")] == [(a, "s1")]
    ask(saver, a, Model(message(answer("insufficient_evidence", "n/a"))), "More?")
    with pytest.raises(StaleCheckpointError):
        delete_thread(saver, a, checkpoint_id=first.checkpoint_id)  # the user saw an older state
    delete_thread(saver, a, checkpoint_id=latest(saver, a))
    assert [t.thread_id for t in list_threads(saver)] == [b] and not list(
        saver.list({"configurable": {"thread_id": a}})
    )
    with pytest.raises(ThreadNotFoundError):
        delete_thread(saver, a, checkpoint_id="x")


def test_the_database_lives_outside_the_repository_unless_configured(monkeypatch, tmp_path):
    monkeypatch.delenv(conversation.DB_ENV, raising=False)
    monkeypatch.setattr(conversation.Path, "home", lambda: tmp_path)
    assert default_db_path() == tmp_path / ".ledgerwizard" / "memory" / "conversations.sqlite"
    monkeypatch.setenv(conversation.DB_ENV, str(tmp_path / "x.sqlite"))
    assert default_db_path() == tmp_path / "x.sqlite"
    with open_store() as store:
        assert list(store.list(None)) == []
    assert (tmp_path / "x.sqlite").exists()


def test_the_stateful_graph_can_be_drawn():
    dot = graph_dot({"record_run", "human_review"}, DRAWING)
    assert '"record_run" [label="record_run", style="rounded,filled"' in dot and '"publish"' in dot
    assert "human_review" in graph_mermaid(DRAWING) and "human_review" not in graph_mermaid()


# ------------------------------------------------------------------------------------- MCP lifecycle


def test_an_mcp_connection_ends_when_a_turn_pauses_and_the_decision_restores_its_record(env, saver, tid):  # noqa: F811
    scenario = SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS, context=make_context())
    served = Retrieval(None, None, None, RetrievalSettings(top_k=3, candidates=10))  # what the backend serves (CONFIG)
    model = Model(message(search("total due")), message(answer(cites=[(env.hits[0].hit.chunk_id, DOCS[0].text[:20])])))
    with McpRetrieval(env.server, scenario, CONFIG) as backend:
        turn = ask_in_thread(
            saver,
            tid,
            served,
            scenario,
            "What is due?",
            CFG,
            new=True,
            review=True,
            settings=Settings(),
            model_client=model,
            retrieval_backend=backend,
        )
    assert (turn.status, turn.result.retrieval_backend, len(env.calls)) == ("paused", "mcp (stdio)", 1)
    assert [c["query"] for c in turn.result.backend_calls] == ["total due"]
    assert turn.result.generation.input_tokens == 2400 and turn.result.generation.est_cost_usd > 0
    with pytest.raises(Exception):
        backend.search("again", None)  # the connection ended with the invocation
    approved = decide_review(
        saver, tid, scenario, decision(turn), checkpoint_id=turn.checkpoint_id, settings=Settings()
    )
    assert (approved.status, len(env.calls)) == ("approved", 1)  # no MCP server needed to decide
    assert approved.result.retrieval_backend == "mcp (stdio)" and approved.result == turn.result


def test_a_backend_serving_another_configuration_is_refused_before_any_model_call(env, saver, tid):  # noqa: F811
    scenario = SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS, context=make_context())
    model = Model(message(answer()))
    with McpRetrieval(env.server, scenario, CONFIG) as backend:  # serves top-k 3 of 10 candidates
        turn = ask_in_thread(
            saver,
            tid,
            Retrieval(None, None, None, RetrievalSettings(top_k=5, candidates=10)),
            scenario,
            "What is due?",
            CFG,
            new=True,
            settings=Settings(),
            model_client=model,
            retrieval_backend=backend,
        )
    assert (turn.status, turn.recorded, model.requests) == ("failed", False, [])
    assert "top_k 3 (backend) vs 5 (this run)" in turn.result.error
    with McpRetrieval(env.server, scenario, CONFIG) as backend:
        custom = ask_in_thread(
            saver,
            tid,
            Retrieval(
                None,
                None,
                None,
                RetrievalSettings(
                    top_k=3,
                    candidates=10,
                    collection="mine",
                    chunking=dataclasses.replace(conversation.ChunkingConfig(), chunk_size=128),
                ),
            ),
            scenario,
            "x",
            CFG,
            new=True,
            settings=Settings(),
            model_client=model,
            retrieval_backend=backend,
        )
    assert "custom chunking is not supported" in custom.result.error and "collection 'mine'" in custom.result.error
    no_config = SimpleNamespace(name="x", calls=[], search=None, preflight=lambda: "")
    turn = ask_in_thread(
        saver,
        tid,
        Retrieval(None, None),
        scenario,
        "x",
        CFG,
        new=True,
        settings=Settings(),
        model_client=model,
        retrieval_backend=no_config,
    )
    assert "does not declare the configuration it serves" in turn.result.error


def test_thread_config_is_hashable_configuration_only():
    assert dataclasses.is_dataclass(CFG) and hash(CFG) == hash(ThreadConfig())


def test_locks_work_across_python_threads(saver):
    tid, inside, release, outcome = new_thread_id(), threading.Event(), threading.Event(), []

    def holder():
        with thread_lock(saver, tid):
            inside.set()
            release.wait(5)

    worker = threading.Thread(target=holder)
    worker.start()
    inside.wait(5)
    try:
        with thread_lock(saver, tid):
            outcome.append("entered")
    except ConcurrentOperationError:
        outcome.append("refused")
    release.set()
    worker.join(5)
    assert outcome == ["refused"]
