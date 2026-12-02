"""Integration: stateful LangGraph conversations over the real scenario files with real SQLite checkpoints.

Qdrant local mode, fake embeddings, the offline stand-in model behind ChatAnthropic (or scripted responses) and a
temporary SQLite file per test. Each step reopens the database (and the services) the way the app does, so every
turn and every review decision starts from what was persisted. No API call, no model download, no LangSmith.

* Demo A: follow-up questions in one thread, database closed and reopened between turns.
* Demo B: a review pause survives closing the services and the database; resuming publishes once, without model
  calls or searches; approval and rejection.
* Demo C: isolation, stale and incompatible inputs, missing threads, evidence and budget rules per turn, memory
  bounds, store and retrieval failures, MCP cleanup on pause.
"""

import json

import anthropic
import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient
from test_mcp_stdio import alive, expected, params
from test_unit_agentic import Model, search
from test_unit_rag import message

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.mcp_retrieval.client import McpRetrieval
from ledger_wizard.rag import agentic
from ledger_wizard.rag.agentic import HISTORY_HEADER, AgenticMockClient
from ledger_wizard.rag.conversation import (
    MEMORY_CHARS,
    MEMORY_TURNS,
    ConversationError,
    IncompatibleThreadError,
    ReviewConflictError,
    ThreadConfig,
    ThreadNotFoundError,
    ask_in_thread,
    decide_review,
    delete_thread,
    list_threads,
    new_thread_id,
    open_store,
    thread_info,
)
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration
CFG = ThreadConfig(candidates=10)
SI_0042 = ["What is the total of invoice SI-0042?", "How much has been paid?", "How much is still outstanding?"]


class Recorder(AgenticMockClient):
    """The offline stand-in model, recording every request it receives."""

    def __init__(self):
        self.requests = []

    def create(self, **request):
        self.requests.append(json.loads(json.dumps(request)))
        return super().create(**request)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fresh services per call (as after a restart) over one Qdrant index, plus a retrieval call counter."""
    def no_api(*a, **k):
        raise AssertionError("no API client may be created in these tests")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client = QdrantClient(":memory:")
    scenarios = {n: load_scenario(n) for n in ("a_normal", "b_duplicate")}
    for s in scenarios.values():
        index_scenario(client, FakeEmbedder(dim=1024), s, payload_index=False)
    searches = []
    real = agentic.retrieve
    monkeypatch.setattr(agentic, "retrieve", lambda *a: searches.append(a[3]) or real(*a))
    yield type("World", (), {"client": client, "scenarios": scenarios, "db": tmp_path / "conversations.sqlite",
                             "searches": searches})
    client.close()


def turn(world, tid, question, *, scenario="a_normal", new=False, review=False, model=None, config=CFG, **kw):
    """One question with a freshly opened database and freshly built services."""
    with open_store(world.db) as saver:
        return ask_in_thread(saver, tid, world.client, FakeEmbedder(dim=1024), world.scenarios[scenario], question,
                             config, new=new, review=review, settings=kw.pop("settings", Settings()),
                             model_client=model or Recorder(), **kw)


def decide(world, paused, verdict="approve", reason="", *, scenario="a_normal", checkpoint=None, config=CFG):
    with open_store(world.db) as saver:
        return decide_review(saver, paused.thread_id, world.scenarios[scenario], config,
                             {"thread_id": paused.thread_id, "turn": paused.turn,
                              "review_id": paused.review["review_id"], "decision": verdict, "reason": reason},
                             checkpoint_id=checkpoint or paused.checkpoint_id, settings=Settings())


def cited_chunks_were_delivered_in_this_turn(t):
    delivered = {s.chunk_id for s in t.result.context.sources}
    turn_labels = {label for s in t.result.searches for label in s.delivered}
    return (all(c.verified and c.chunk_id in delivered for c in t.result.citations)
            and {s.label for s in t.result.context.sources} == turn_labels)


# ---------------------------------------------------------------------------------------------------- demo A


def test_demo_a_follow_up_questions_across_database_reopens(world):
    tid, models, turns = new_thread_id(), [], []
    for i, question in enumerate(SI_0042):
        models.append(Recorder())
        turns.append(turn(world, tid, question, new=i == 0, model=models[-1]))
    first, second, third = turns
    assert [t.turn for t in turns] == [1, 2, 3] and all(t.status == "completed" for t in turns)
    assert "3,000.00" in first.result.answer.answer and first.result.citation_state == "verified"
    # the first request is the stateless one; follow-ups carry the bounded history and nothing else from before
    assert HISTORY_HEADER not in models[0].requests[0]["messages"][0]["content"]
    for model, before in ((models[1], first.history), (models[2], second.history)):
        task = model.requests[0]["messages"][0]["content"]
        assert task.endswith(json.dumps(before, ensure_ascii=False, indent=1)) and len(model.requests[0]["messages"]) == 1
        assert len(json.dumps(before)) <= MEMORY_CHARS
    first_search = models[1].requests[1]["messages"][1]["content"][0]  # the stand-in resolved "paid" via the history
    assert first_search["input"]["query"] == "How much has been paid? si-0042 0042"
    for t in turns:  # every answer rests on evidence retrieved in its own turn
        assert t.result.searches and cited_chunks_were_delivered_in_this_turn(t)
        assert t.result.llm_calls == 3  # budgets start again each turn
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert (info.turns, [r["status"] for r in info.log]) == (3, ["completed"] * 3)
    assert [m["turn"] for m in info.memory] == [t.turn for t in turns if t.result.outcome == "answered"]


# ---------------------------------------------------------------------------------------------------- demo B


@pytest.mark.parametrize("verdict", ["approve", "reject"])
def test_demo_b_review_survives_a_restart_and_resumes_without_new_work(world, verdict):
    tid, model = new_thread_id(), Recorder()
    paused = turn(world, tid, SI_0042[0], new=True, review=True, model=model)
    assert (paused.status, paused.published, paused.history) == ("paused", False, [])
    calls, searched = len(model.requests), len(world.searches)
    world.client.close()  # the services are gone, too: resuming needs neither Qdrant nor a model
    world.client = None
    with open_store(world.db) as saver:  # what a restarted app sees
        (info,) = list_threads(saver, "a_normal")
    assert (info.status, info.review, info.checkpoint_id) == ("paused", paused.review, paused.checkpoint_id)
    assert info.review["candidate"] == paused.result.answer.model_dump()  # the same candidate is restored
    done = decide(world, paused, verdict, reason="checked against D002" if verdict == "reject" else "")
    assert (len(model.requests), len(world.searches)) == (calls, searched)  # no model call, no search
    assert [e["node"] for e in done.result.events] == ["human_review", "publish"]
    assert (done.result.llm_calls, done.result.tool_calls) == (paused.result.llm_calls, paused.result.tool_calls)
    published = verdict == "approve"
    assert (done.status, done.published, len(done.history)) == (
        "approved" if published else "rejected", published, 1 if published else 0)
    with pytest.raises(ReviewConflictError, match="no review is pending"):
        decide(world, paused, verdict, checkpoint=done.checkpoint_id)  # a repeated decision changes nothing
    with pytest.raises(ReviewConflictError, match="stale decision|no review is pending"):
        decide(world, paused, "approve")
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert len(info.memory) == (1 if published else 0) and len(info.log) == 1
    assert info.log[0]["reason"] == ("" if published else "checked against D002")


# ---------------------------------------------------------------------------------------------------- demo C


def test_demo_c_threads_are_isolated_per_scenario(world):
    a, b = new_thread_id(), new_thread_id()
    turn(world, a, SI_0042[0], new=True)
    model = Recorder()
    turn(world, b, "What is the amount of the invoice?", scenario="b_duplicate", new=True, model=model)
    turn(world, b, "Was it paid?", scenario="b_duplicate", model=model)
    sent = json.dumps(model.requests)
    assert "SI-0042" not in sent and "si-0042" not in sent  # thread A's memory never reaches thread B
    with open_store(world.db) as saver:
        assert [t.thread_id for t in list_threads(saver, "b_duplicate")] == [b]
        assert {t.thread_id for t in list_threads(saver)} == {a, b}
    with pytest.raises(IncompatibleThreadError, match="scenario"):
        turn(world, a, "x", scenario="b_duplicate")


def test_demo_c_stale_documents_and_changed_settings_are_detected(world):
    tid = new_thread_id()
    paused = turn(world, tid, SI_0042[0], new=True, review=True)
    original = world.scenarios["a_normal"]
    docs = [d.model_copy(update={"text": d.text.replace("3,000.00", "3,500.00")}) for d in original.documents]
    world.scenarios["a_normal"] = original.model_copy(update={"documents": docs})
    with pytest.raises(IncompatibleThreadError, match="documents"):
        decide(world, paused)  # a decision about evidence that no longer matches the documents
    world.scenarios["a_normal"] = original
    for change, field in ((dict(config=ThreadConfig(candidates=12)), "retrieval"),
                          (dict(settings=Settings(model="claude-sonnet-5-5")), "model")):
        with pytest.raises(IncompatibleThreadError, match=field):
            turn(world, tid, "x", **change)
    assert decide(world, paused).status == "approved"


def test_demo_c_missing_deleted_and_busy_threads(world):
    tid = new_thread_id()
    with pytest.raises(ThreadNotFoundError):
        turn(world, tid, SI_0042[0])
    paused = turn(world, tid, SI_0042[0], new=True, review=True)
    with pytest.raises(ConversationError, match="awaiting a human decision"):
        turn(world, tid, SI_0042[1])
    with open_store(world.db) as saver:
        delete_thread(saver, tid)
        assert list_threads(saver) == [] and not list(saver.list(None))
    with pytest.raises(ThreadNotFoundError):
        decide(world, paused)


def test_demo_c_pending_evidence_is_never_delivered_or_remembered(world):
    tid = new_thread_id()
    broken = Model(message(search("SI-0042 invoice total")), RuntimeError("connection reset"))
    failed = turn(world, tid, SI_0042[0], new=True, model=broken)
    assert (failed.status, failed.result.termination, failed.result.context.sources) == ("failed", "api_error", [])
    assert failed.result.undelivered and failed.history == []
    again = turn(world, tid, SI_0042[0])
    assert again.status == "completed" and again.result.llm_calls == 3 and again.turn == 2


def test_demo_c_memory_stays_bounded_over_many_turns(world):
    tid, model = new_thread_id(), Recorder()
    questions = [f"What is the total of invoice {ref}?" for ref in ("SI-0042", "NW-118")] * 3
    for i, question in enumerate(questions):
        last = turn(world, tid, question, new=i == 0, model=model)
    answered = list(range(1, 7))
    assert len(last.history) <= MEMORY_TURNS and [h["turn"] for h in last.history] == answered[-len(last.history):]
    history = model.requests[-1]["messages"][0]["content"].split(HISTORY_HEADER, 1)[1]
    assert len(json.loads(history)) <= MEMORY_TURNS and len(history) <= MEMORY_CHARS + 500  # indented JSON


def test_demo_c_store_and_retrieval_failures(world, tmp_path):
    (tmp_path / "dir.sqlite").mkdir()
    with pytest.raises(Exception):
        with open_store(tmp_path / "dir.sqlite"):
            pass  # a path that cannot be a database fails before anything runs
    tid = new_thread_id()
    model = Recorder()
    missing = turn(world, tid, SI_0042[0], new=True, model=model, scenario="a_normal",
                   config=ThreadConfig(candidates=10, collection="no_such_collection"))
    assert (missing.status, missing.result.outcome, model.requests) == ("failed", "retrieval_failed", [])
    with open_store(world.db) as saver:
        assert list_threads(saver) == []  # a failed preflight records nothing


def test_demo_c_mcp_connection_ends_when_the_turn_pauses(world, tmp_path):
    pid_file, tid = tmp_path / "server.pid", new_thread_id()
    scenario = world.scenarios["a_normal"]
    with open_store(world.db) as saver:
        with McpRetrieval(params("a_normal", "--pid-file", str(pid_file)), scenario, expected(),
                          timeout_s=30.0) as backend:
            paused = ask_in_thread(saver, tid, None, None, scenario, SI_0042[0], CFG, new=True, review=True,
                                   settings=Settings(), model_client=Recorder(), retrieval_backend=backend)
    assert paused.status == "paused" and paused.result.backend_calls
    assert not alive(int(pid_file.read_text(encoding="utf-8")))  # nothing outlives the paused invocation
    assert decide(world, paused).status == "approved"  # resuming starts no server
