"""Integration: stateful LangGraph conversations over the real scenario files with real SQLite checkpoints.

Qdrant local mode, fake embeddings, the offline stand-in model behind ChatAnthropic (or scripted responses) and a
temporary SQLite file per test. Each step reopens the database (and the services) the way the app does, so every
turn and every review decision starts from what was persisted. No API call, no model download, no LangSmith.

* Demo A: follow-up questions in one thread, database closed and reopened between turns.
* Demo B: a review pause survives closing the services and the database; resuming publishes once, without model
  calls or searches; approval and rejection; the recorded execution (backend, events, timings, cost) is restored.
* Demo C: isolation, stale and incompatible inputs, missing threads, evidence and budget rules per turn, memory
  bounds, store and retrieval failures, MCP cleanup on pause.
* Concurrency: two SQLite connections in two Python threads (the supported single-process case).
"""

import json
import threading

import anthropic
import pytest
from conftest import FakeEmbedder, retrieval_from
from qdrant_client import QdrantClient
from test_mcp_stdio import alive, expected, params
from test_unit_agentic import Model, search
from test_unit_rag import message

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.mcp_retrieval.client import McpRetrieval
from ledger_wizard.rag import agentic
from ledger_wizard.rag.agentic import AgenticMockClient
from ledger_wizard.rag.conversation import (
    HISTORY_HEADER,
    MEMORY_CHARS,
    MEMORY_TURNS,
    ConcurrentOperationError,
    ConversationError,
    IncompatibleThreadError,
    ReviewConflictError,
    StaleCheckpointError,
    ThreadConfig,
    ThreadNotFoundError,
    ask_in_thread,
    decide_review,
    delete_thread,
    history_block,
    list_threads,
    new_thread_id,
    open_store,
    thread_info,
)
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration
CFG = ThreadConfig()
SI_0042 = ["What is the total of invoice SI-0042?", "How much has been paid?", "How much is still outstanding?"]


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fresh services per call (as after a restart) over one Qdrant index, plus retrieval and model-request logs."""

    def no_api(*a, **k):
        raise AssertionError("no API client may be created in these tests")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    client = QdrantClient(":memory:")
    scenarios = {n: load_scenario(n) for n in ("a_normal", "b_duplicate")}
    for s in scenarios.values():
        index_scenario(client, FakeEmbedder(dim=1024), s, payload_index=False)
    searches, sent = [], []
    real_retrieve, real_create = agentic.retrieve, AgenticMockClient.create
    monkeypatch.setattr(agentic, "retrieve", lambda *a: searches.append(a[3]) or real_retrieve(*a))

    def create(self, **request):  # the default stand-in the host builds (it hands over the thread's memory)
        sent.append(json.loads(json.dumps(request)) | {"history_given": list(self.history)})
        return real_create(self, **request)

    monkeypatch.setattr(AgenticMockClient, "create", create)
    yield type(
        "World",
        (),
        {
            "client": client,
            "scenarios": scenarios,
            "db": tmp_path / "conversations.sqlite",
            "searches": searches,
            "sent": sent,
        },
    )
    client.close()


def latest(world, tid):
    with open_store(world.db) as saver:
        return thread_info(saver, tid).checkpoint_id


def turn(
    world, tid, question, *, scenario="a_normal", new=False, review=False, model=None, config=CFG, checkpoint=None, **kw
):
    """One question with a freshly opened database and freshly built services, continuing from what is stored."""
    kw.setdefault("candidates", 10)
    if not new and checkpoint is None:
        checkpoint = latest(world, tid)
    with open_store(world.db) as saver:
        return ask_in_thread(
            saver,
            tid,
            retrieval_from(kw, world.client, FakeEmbedder(dim=1024)),
            world.scenarios[scenario],
            question,
            config,
            new=new,
            checkpoint_id=checkpoint,
            review=review,
            settings=kw.pop("settings", Settings()),
            model_client=model,
            **kw,
        )


def decide(world, paused, verdict="approve", reason="", *, scenario="a_normal", checkpoint=None, db=None):
    with open_store(db or world.db) as saver:
        return decide_review(
            saver,
            paused.thread_id,
            world.scenarios[scenario],
            {
                "thread_id": paused.thread_id,
                "turn": paused.turn,
                "review_id": paused.review["review_id"],
                "decision": verdict,
                "reason": reason,
            },
            checkpoint_id=checkpoint or paused.checkpoint_id,
            settings=Settings(),
        )


def cited_chunks_were_delivered_in_this_turn(t):
    delivered = {s.chunk_id for s in t.result.context.sources}
    turn_labels = {label for s in t.result.searches for label in s.delivered}
    return (
        all(c.verified and c.chunk_id in delivered for c in t.result.citations)
        and {s.label for s in t.result.context.sources} == turn_labels
    )


# ---------------------------------------------------------------------------------------------------- demo A


def test_demo_a_follow_up_questions_across_database_reopens(world):
    tid, turns, first_requests = new_thread_id(), [], []
    for i, question in enumerate(SI_0042):
        before = len(world.sent)
        turns.append(turn(world, tid, question, new=i == 0))
        first_requests.append(world.sent[before])
    first, second, third = turns
    assert [t.turn for t in turns] == [1, 2, 3] and all(t.status == "completed" for t in turns)
    assert "3,000.00" in first.result.answer.answer and first.result.citation_state == "verified"
    # the first request is the stateless one; follow-ups carry exactly the rendered history block, nothing else
    assert HISTORY_HEADER not in first_requests[0]["messages"][0]["content"]
    for request, before in ((first_requests[1], first.history), (first_requests[2], second.history)):
        task = request["messages"][0]["content"]
        assert task.endswith(history_block(before)) and len(request["messages"]) == 1
        assert len(history_block(before)) <= MEMORY_CHARS and request["history_given"] == before
    follow_up_search = world.sent[[i for i, r in enumerate(world.sent) if r is first_requests[1]][0] + 1]
    assert follow_up_search["messages"][1]["content"][0]["input"]["query"] == "How much has been paid? si-0042 0042"
    for t in turns:  # every answer rests on evidence retrieved in its own turn
        assert t.result.searches and cited_chunks_were_delivered_in_this_turn(t)
        assert t.result.llm_calls == 3  # budgets start again each turn
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert (info.turns, [r["status"] for r in info.log]) == (3, ["completed"] * 3)
    assert [m["turn"] for m in info.memory] == [t.turn for t in turns if t.result.outcome == "answered"]
    assert info.result == third.result  # the latest turn, restored from the database


# ---------------------------------------------------------------------------------------------------- demo B


@pytest.mark.parametrize("verdict", ["approve", "reject"])
def test_demo_b_review_survives_a_restart_and_resumes_without_new_work(world, verdict):
    tid = new_thread_id()
    paused = turn(world, tid, SI_0042[0], new=True, review=True)
    assert (paused.status, paused.published, paused.history) == ("paused", False, [])
    calls, searched = len(world.sent), len(world.searches)
    world.client.close()  # the services are gone, too: resuming needs neither Qdrant nor a model
    world.client = None
    with open_store(world.db) as saver:  # what a restarted app sees
        (info,) = list_threads(saver, "a_normal")
    assert (info.status, info.review, info.checkpoint_id) == ("paused", paused.review, paused.checkpoint_id)
    assert info.review["candidate"] == paused.result.answer.model_dump()  # the same candidate is restored
    assert info.result == paused.result
    done = decide(world, paused, verdict, reason="checked against D002" if verdict == "reject" else "")
    assert (len(world.sent), len(world.searches)) == (calls, searched)  # no model call, no search
    assert [e["node"] for e in done.events] == ["human_review", "publish"]
    assert done.result == paused.result  # backend, generation events, timings, usage and cost as recorded
    assert done.result.events[-1]["node"] == "finalize" and done.result.retrieval_backend == "local"
    published = verdict == "approve"
    assert (done.status, done.published, len(done.history)) == (
        "approved" if published else "rejected",
        published,
        1 if published else 0,
    )
    with pytest.raises(ReviewConflictError, match="no review is pending"):
        decide(world, paused, verdict, checkpoint=done.checkpoint_id)  # a repeated decision changes nothing
    with pytest.raises(ReviewConflictError, match="no review is pending"):
        decide(world, paused, "approve")
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert len(info.memory) == (1 if published else 0) and len(info.log) == 1
    assert info.log[0]["reason"] == ("" if published else "checked against D002")


# ---------------------------------------------------------------------------------------------------- demo C


def test_demo_c_threads_are_isolated_per_scenario(world):
    a, b = new_thread_id(), new_thread_id()
    turn(world, a, SI_0042[0], new=True)
    start = len(world.sent)
    turn(world, b, "What is the amount of the invoice?", scenario="b_duplicate", new=True)
    turn(world, b, "Was it paid?", scenario="b_duplicate")
    sent = json.dumps(world.sent[start:])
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
    with pytest.raises(IncompatibleThreadError, match="documents changed"):
        decide(world, paused)  # a decision about evidence that no longer matches the documents
    world.scenarios["a_normal"] = original
    for change, field in (
        (dict(candidates=12), "retrieval.candidates: 10 → 12"),
        (dict(settings=Settings(model="claude-sonnet-5-5")), "model.model"),
    ):
        with pytest.raises(IncompatibleThreadError, match=field):
            turn(world, tid, "x", **change)
    assert decide(world, paused).status == "approved"


def test_demo_c_missing_deleted_and_busy_threads(world):
    tid = new_thread_id()
    with pytest.raises(ThreadNotFoundError):
        turn(world, tid, SI_0042[0], checkpoint="x")
    paused = turn(world, tid, SI_0042[0], new=True, review=True)
    with pytest.raises(ConversationError, match="awaiting a human decision"):
        turn(world, tid, SI_0042[1])
    with open_store(world.db) as saver:
        delete_thread(saver, tid, checkpoint_id=paused.checkpoint_id)
        assert list_threads(saver) == [] and not list(saver.list(None))
    with pytest.raises(ThreadNotFoundError):
        decide(world, paused)
    with pytest.raises(ThreadNotFoundError):
        turn(world, tid, SI_0042[1], checkpoint=paused.checkpoint_id)  # nothing recreates a deleted thread


def test_demo_c_pending_evidence_is_never_delivered_or_remembered(world):
    tid = new_thread_id()
    broken = Model(message(search("SI-0042 invoice total")), RuntimeError("connection reset"))
    failed = turn(world, tid, SI_0042[0], new=True, model=broken)
    assert (failed.status, failed.result.termination, failed.result.context.sources) == ("failed", "api_error", [])
    assert failed.result.undelivered and failed.history == []
    again = turn(world, tid, SI_0042[0])
    assert again.status == "completed" and again.result.llm_calls == 3 and again.turn == 2


def test_demo_c_memory_stays_bounded_over_many_turns(world):
    tid = new_thread_id()
    questions = [f"What is the total of invoice {ref}?" for ref in ("SI-0042", "NW-118")] * 3
    for i, question in enumerate(questions):
        before = len(world.sent)
        last = turn(world, tid, question, new=i == 0)
    assert len(last.history) <= MEMORY_TURNS and [h["turn"] for h in last.history] == list(
        range(7 - len(last.history), 7)
    )
    task = world.sent[before]["messages"][0]["content"]
    block = task[task.index("\n\n" + HISTORY_HEADER) :]
    assert len(block) <= MEMORY_CHARS and len(json.loads(block.split(HISTORY_HEADER, 1)[1])) <= MEMORY_TURNS


def test_demo_c_store_and_retrieval_failures(world, tmp_path):
    (tmp_path / "dir.sqlite").mkdir()
    with pytest.raises(Exception):
        with open_store(tmp_path / "dir.sqlite"):
            pass  # a path that cannot be a database fails before anything runs
    tid = new_thread_id()
    start = len(world.sent)
    missing = turn(world, tid, SI_0042[0], new=True, collection="no_such_collection")
    assert (missing.status, missing.recorded, missing.result.outcome, world.sent[start:]) == (
        "failed",
        False,
        "retrieval_failed",
        [],
    )
    with open_store(world.db) as saver:
        assert list_threads(saver) == []  # a failed preflight records nothing


def test_demo_c_mcp_connection_ends_when_the_turn_pauses(world, tmp_path):
    pid_file, tid = tmp_path / "server.pid", new_thread_id()
    scenario = world.scenarios["a_normal"]
    with open_store(world.db) as saver:
        with McpRetrieval(
            params("a_normal", "--pid-file", str(pid_file)), scenario, expected(), timeout_s=30.0
        ) as backend:
            paused = ask_in_thread(
                saver,
                tid,
                Retrieval(None, None, None, RetrievalSettings(candidates=10)),
                scenario,
                SI_0042[0],
                CFG,
                new=True,
                review=True,
                settings=Settings(),
                retrieval_backend=backend,
            )
    assert paused.status == "paused" and paused.result.backend_calls
    assert not alive(int(pid_file.read_text(encoding="utf-8")))  # nothing outlives the paused invocation
    done = decide(world, paused)  # resuming starts no server
    assert done.status == "approved" and done.result.retrieval_backend == "mcp (stdio)"
    assert done.result.backend_calls == paused.result.backend_calls


# ---------------------------------------------------------------------------------------------------- concurrency


def race(*operations):
    """Start the operations together in separate Python threads; return (outcome, value) per operation."""
    barrier, results = threading.Barrier(len(operations)), [None] * len(operations)

    def run(i, op):
        barrier.wait()
        try:
            results[i] = ("ok", op())
        except ConversationError as exc:
            results[i] = (type(exc).__name__, str(exc))

    workers = [threading.Thread(target=run, args=(i, op)) for i, op in enumerate(operations)]
    for w in workers:
        w.start()
    for w in workers:
        w.join(60)
    return results


@pytest.mark.parametrize("attempt", range(5))
def test_conflicting_decisions_from_two_connections_only_one_wins(world, attempt):
    tid = new_thread_id()
    paused = turn(world, tid, SI_0042[0], new=True, review=True)
    results = race(lambda: decide(world, paused, "approve"), lambda: decide(world, paused, "reject", reason="no"))
    wins = [(i, r[1]) for i, r in enumerate(results) if r[0] == "ok"]
    assert len(wins) == 1, results
    ((i, won),) = wins
    assert won.status == ("approved", "rejected")[i]  # the winner gets its own, truthful result
    assert results[1 - i][0] in ("ConcurrentOperationError", "ReviewConflictError", "StaleCheckpointError")
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert (info.status, len(info.log), len(info.memory)) == (won.status, 1, 1 if won.status == "approved" else 0)


class Gate(AgenticMockClient):
    """The stand-in model, held at its first call until released: an operation that is still running."""

    def __init__(self):
        super().__init__()
        self.inside, self.release = threading.Event(), threading.Event()

    def create(self, **request):
        self.inside.set()
        assert self.release.wait(30)
        return super().create(**request)


def in_background(fn):
    out = {}
    worker = threading.Thread(target=lambda: out.update(value=fn()))
    worker.start()
    return worker, out


def test_a_follow_up_cannot_be_lost_to_a_concurrent_one(world):
    tid = new_thread_id()
    first = turn(world, tid, SI_0042[0], new=True)
    gate = Gate()
    worker, out = in_background(lambda: turn(world, tid, SI_0042[1], model=gate, checkpoint=first.checkpoint_id))
    assert gate.inside.wait(30)
    with pytest.raises(ConcurrentOperationError):
        turn(world, tid, SI_0042[2], checkpoint=first.checkpoint_id)  # the second question is refused, visibly
    gate.release.set()
    worker.join(60)
    assert out["value"].turn == 2
    with pytest.raises(StaleCheckpointError):
        turn(world, tid, SI_0042[2], checkpoint=first.checkpoint_id)  # retried from the old view: still refused
    with open_store(world.db) as saver:
        info = thread_info(saver, tid)
    assert [r["question"] for r in info.log] == SI_0042[:2]  # nothing silently overwritten or merged


def test_deletion_cannot_succeed_while_a_turn_is_running(world):
    tid = new_thread_id()
    first = turn(world, tid, SI_0042[0], new=True)
    gate = Gate()
    worker, out = in_background(lambda: turn(world, tid, SI_0042[1], model=gate, checkpoint=first.checkpoint_id))
    assert gate.inside.wait(30)
    with open_store(world.db) as other, pytest.raises(ConcurrentOperationError):
        delete_thread(other, tid, checkpoint_id=first.checkpoint_id)
    gate.release.set()
    worker.join(60)
    with open_store(world.db) as saver:
        with pytest.raises(StaleCheckpointError):
            delete_thread(saver, tid, checkpoint_id=first.checkpoint_id)  # the user saw an older state
        assert thread_info(saver, tid).turns == 2
        delete_thread(saver, tid, checkpoint_id=out["value"].checkpoint_id)
        assert list_threads(saver) == []
