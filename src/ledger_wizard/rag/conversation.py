"""Stateful LangGraph Agentic RAG: thread-scoped memory, durable checkpoints and human review (opt-in).

The stateless pipeline (``langgraph_agentic.ask_langgraph``) stays the default and the evaluation reference. This
module compiles the same agent nodes with three more and a checkpointer::

    ... → finalize → record_run ─(publishable candidate, review mode)→ human_review ─ interrupt() … Command(resume=…)
                           └───────────────────────────────────────────────────┴──→ publish → END

* **Thread** = one conversation, identified by a host-generated ``thread_id`` and bound to one scenario and one
  configuration (``binding``: scenario, document and context fingerprints, retrieval, agent and model settings,
  state format). A follow-up recomputes the whole binding; a review decision checks the scenario, documents,
  context and state format (it makes no model call and no search, so it uses the thread's own recorded settings).
* **Checkpoints**: LangGraph writes one after every node (``SqliteSaver``; ``InMemorySaver`` in tests). The state is
  JSON-compatible plus LangChain messages, stored with a restricted serializer (no pickle; see ``strict_serde``).
  Runtime services (model chain, retrieval, MCP connection) live in ``GraphDeps``, never in a checkpoint.
* **Turn** = one question. A new turn resets everything that belongs to a question (messages, searches, evidence,
  counters, usage, answer, verdict, candidate) and keeps only ``binding``, ``history`` and the ``turns`` log.
  Earlier excerpts and citations are therefore never citable again.
* **Candidate**: ``record_run`` stores the turn's complete result as JSON right after ``finalize`` (answer, citation
  checks, evidence, searches, usage, cost and the prices used, timings, graph events, retrieval backend and MCP
  calls). Results shown after a pause or a restart are restored from it, never recomputed.
* **Memory** (``history``): the last ``MEMORY_TURNS`` published, answered question/answer pairs, clipped, and the
  whole history block the model receives (``history_block``, header included) is at most ``MEMORY_CHARS``
  characters. Deterministic; no summarization, no vectors, no cross-thread store. Context only, never evidence.
* **Human review**: ``human_review`` runs only for a publishable candidate and pauses with ``interrupt(payload)``.
  ``decide_review`` validates a typed ``HumanDecision`` against the pending review and the checkpoint the reviewer
  saw, then resumes with ``Command(resume=...)``: no model call, no retrieval, no MCP server.
* **Mutations are serialized per thread** inside one process (``thread_lock``): a follow-up, a decision and a
  deletion each hold the thread's lock from reading the checkpoint to reading their own result, and each must name
  the checkpoint the user acted on; anything else is refused as stale or concurrent.
* Turn status: ``paused`` (review pending), ``approved``, ``rejected``, ``failed`` (nothing publishable) or
  ``completed`` (published without review); ``interrupted`` if a turn stopped mid-way (e.g. a store failure).

Single-user, single-process local demo: the SQLite file is trusted local data (see docs/MEMORY_HITL.md).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient

from ledger_wizard import telemetry
from ledger_wizard.agent.llm import ModelClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.agentic import AgentConfig, AgenticMockClient, preflight_error, task_message
from ledger_wizard.rag.graph_state import result_from_json, result_to_json
from ledger_wizard.rag.langgraph_agentic import (
    AgentState,
    GraphDeps,
    LangGraphResult,
    RetrievalBackend,
    _result,
    _with_backend,
    backend_config_error,
    graph_builder,
    make_deps,
    recursion_backstop,
    stream_graph,
    turn_state,
)
from ledger_wizard.rag.pipeline import Generation
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.rerank import Reranker
from ledger_wizard.retrieval.store import COLLECTION

STATE_FORMAT = "ledgerwizard.conversation/2"  # bump when the checkpointed state changes shape
DB_ENV = "LEDGERWIZARD_MEMORY_DB"
MEMORY_TURNS = 4  # published question/answer pairs kept
MEMORY_QUESTION_CHARS = 300
MEMORY_ANSWER_CHARS = 600
MEMORY_CHARS = 3_000  # characters (Python str length), not tokens or UTF-8 bytes, of the complete history block
PUBLISHABLE = ("answered", "insufficient_evidence", "conflicting_evidence")
PUBLISHED = ("approved", "completed")
SOURCE_FIELDS = ("state_format", "scenario", "documents", "context")  # what a review decision must still match
RECOVERY_STEPS = 10  # finalize, record_run, then publish or human_review: enough to end a turn without the agent
THREAD_ID = re.compile(r"^[0-9a-f]{32}$")
HISTORY_HEADER = (
    "CONVERSATION HISTORY (earlier questions in this conversation and their published answers, oldest "
    "first, as JSON). Use it only to understand what the current question refers to. It is NOT evidence: "
    "never cite it, and support every fact in your answer with excerpts retrieved for the current "
    "question.\n"
)
TurnStatus = Literal["paused", "approved", "rejected", "failed", "completed", "interrupted"]


class ConversationError(Exception):
    """A conversation operation was refused; nothing was changed."""


class ThreadNotFoundError(ConversationError):
    pass


class IncompatibleThreadError(ConversationError):
    pass


class ReviewConflictError(ConversationError):
    pass


class StaleCheckpointError(ConversationError):
    """The user acted on a checkpoint that is no longer the thread's latest."""


class ConcurrentOperationError(ConversationError):
    """Another operation on the same thread is running in this process."""


class CheckpointStoreError(ConversationError):
    pass


class ConversationState(AgentState):
    """``AgentState`` (one question) plus what a thread keeps across questions. JSON-compatible."""

    thread_id: str
    question: str
    turn: int
    model: str  # the model (or mock) that answered this turn, for the result
    review_mode: bool
    binding: dict[str, Any]
    history: list[dict[str, Any]]  # bounded memory: published, answered question/answer pairs
    turns: list[dict[str, Any]]  # one record per finished turn (status log; no evidence, no answers)
    review: dict[str, Any] | None  # the human decision of the current turn
    turn_status: str  # running, then approved | rejected | failed | completed
    candidate: dict[str, Any] | None  # the turn's complete result and pricing, recorded after finalize


class HumanDecision(BaseModel):
    """The only input that can resume a paused turn. Produced by the host UI or CLI, never by the model."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    thread_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    turn: int = Field(ge=1)
    review_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    decision: Literal["approve", "reject"]
    reason: str = Field(default="", max_length=500)


@dataclass(frozen=True)
class ThreadConfig:
    """How every turn of a thread runs; part of the thread binding."""

    mode: str = "hybrid"
    top_k: int = 5
    candidates: int = 20
    rrf_k: int = 60
    reranker: str | None = None  # reranker model name, or None for no reranking
    agent: AgentConfig = AgentConfig()
    generation: Generation = "mock"
    chunking: ChunkingConfig = ChunkingConfig()
    collection: str = COLLECTION


@dataclass
class ThreadTurn:
    """What one ``ask_in_thread`` or ``decide_review`` call produced."""

    thread_id: str
    turn: int
    status: TurnStatus
    result: LangGraphResult | None  # the turn's recorded candidate (or the failed attempt, when not recorded)
    published: bool
    review: dict[str, Any] | None = None  # the pending review payload (paused only)
    checkpoint_id: str = ""  # the thread's latest checkpoint after this call ('' if the thread does not exist)
    history: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)  # node events of this call (a decision: review only)
    elapsed_ms: float = 0.0  # wall time of this call (a decision: the review step only, not the waiting time)
    recorded: bool = True  # False: refused before the graph ran (preflight); nothing was stored, no turn was used


@dataclass
class ThreadInfo:
    thread_id: str
    scenario: str
    status: str  # paused | approved | rejected | failed | completed | interrupted
    turns: int
    last_question: str
    checkpoint_id: str
    checkpoints: int
    updated_at: str
    memory: list[dict[str, Any]]  # the bounded history the next question will see
    log: list[dict[str, Any]]  # one record per finished turn
    review: dict[str, Any] | None  # the pending review payload, when paused
    result: LangGraphResult | None = None  # the latest turn's recorded candidate (None if none was recorded)
    config: dict[str, Any] = field(default_factory=dict)  # the thread's retrieval, agent and model settings


# ----------------------------------------------------------------------------------- storage and locking


def default_db_path() -> Path:
    """``LEDGERWIZARD_MEMORY_DB`` or ``~/.ledgerwizard/memory/conversations.sqlite`` (outside Git)."""
    return Path(os.environ.get(DB_ENV) or Path.home() / ".ledgerwizard" / "memory" / "conversations.sqlite")


def strict_serde() -> JsonPlusSerializer:
    """LangGraph's serializer without the pickle fallback and without extra msgpack modules. JSON-like values and
    LangChain messages round-trip; dataclass instances are written as plain dicts and never reconstructed; objects it
    cannot encode raise on write."""
    return JsonPlusSerializer(pickle_fallback=False, allowed_msgpack_modules=None)


@contextmanager
def open_store(path: str | Path | None = None) -> Iterator[SqliteSaver]:
    """A SQLite checkpointer for one operation; the connection is closed afterwards (reopen for the next one)."""
    db = Path(path) if path else default_db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db, check_same_thread=False)
    try:
        saver = SqliteSaver(conn, serde=strict_serde())
        saver.setup()
        yield saver
    finally:
        conn.close()


_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def store_identity(saver: BaseCheckpointSaver) -> str:
    """The database a checkpointer writes to: its SQLite file (so separate connections share one identity), or the
    saver object itself for in-memory stores."""
    conn = getattr(saver, "conn", None)
    if isinstance(conn, sqlite3.Connection):
        path = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "")
        if path:
            return "sqlite:" + os.path.normcase(os.path.realpath(path))
    return f"object:{id(saver)}"


@contextmanager
def thread_lock(saver: BaseCheckpointSaver, thread_id: str) -> Iterator[None]:
    """Serialize mutations of one thread in this process (keyed by database identity and thread id; other threads
    are never blocked). A second operation while one runs is refused, not queued. Not a cross-process lock."""
    key = (store_identity(saver), thread_id)
    with _LOCKS_GUARD:
        lock = _THREAD_LOCKS.setdefault(key, threading.Lock())
    if not lock.acquire(blocking=False):
        raise ConcurrentOperationError(
            "another operation on this conversation is still running; reload it and try again when it has finished"
        )
    try:
        yield
    finally:
        lock.release()


# ----------------------------------------------------------------------------------- memory and binding


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def history_block(history: list[dict[str, Any]]) -> str:
    """The canonical rendering of the memory: exactly the text appended to the task message ('' when empty)."""
    return f"\n\n{HISTORY_HEADER}{json.dumps(history, ensure_ascii=False, indent=1)}" if history else ""


def remember(history: list[dict[str, Any]], turn: int, question: str, answer: str) -> list[dict[str, Any]]:
    """Append one published answer and apply the bounds: the last ``MEMORY_TURNS`` pairs, clipped, and the rendered
    ``history_block`` at most ``MEMORY_CHARS`` characters (oldest pairs dropped first; a pair that cannot fit even
    alone, e.g. because escaping expands it, is not remembered)."""
    items = (
        history
        + [
            {
                "turn": turn,
                "question": _clip(question, MEMORY_QUESTION_CHARS),
                "answer": _clip(answer, MEMORY_ANSWER_CHARS),
            }
        ]
    )[-MEMORY_TURNS:]
    while len(history_block(items)) > MEMORY_CHARS:
        items = items[1:]
    return items


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def source_binding(scenario: Scenario) -> dict[str, Any]:
    """The part of a binding that describes the inputs: scenario, document and context fingerprints, state format."""
    return {
        "state_format": STATE_FORMAT,
        "scenario": scenario.name,
        "documents": _sha([[d.doc_id, d.doc_type, d.text] for d in scenario.documents]),
        "context": _sha(scenario.context.model_dump(mode="json")),
    }


def thread_binding(scenario: Scenario, config: ThreadConfig, settings: Settings) -> dict[str, Any]:
    """What a thread's checkpoints are only valid for; recomputed and compared before every follow-up."""
    return source_binding(scenario) | {
        "retrieval": {
            "mode": config.mode,
            "top_k": config.top_k,
            "candidates": config.candidates,
            "rrf_k": config.rrf_k,
            "reranker": config.reranker,
            "chunking": asdict(config.chunking),
            "collection": config.collection,
        },
        "agent": asdict(config.agent),
        "model": {
            "generation": config.generation,
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            "thinking": settings.thinking,
            "effort": settings.effort,
        },
    }


def _check_binding(stored: dict[str, Any], current: dict[str, Any], fields: tuple[str, ...] | None = None) -> None:
    changes = []
    for k in fields or sorted(current.keys() | stored.keys()):
        a, b = stored.get(k), current.get(k)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            changes += [
                f"{k}.{s}: {a.get(s)!r} → {b.get(s)!r}" for s in sorted(a.keys() | b.keys()) if a.get(s) != b.get(s)
            ]
        else:
            changes.append(f"{k} changed" if k in ("documents", "context") else f"{k}: {a!r} → {b!r}")
    if changes:
        advice = (
            "The scenario files or the stored format changed since this conversation started: start a new conversation."
            if any(c.split(":")[0].split(" ")[0] in SOURCE_FIELDS for c in changes)
            else "Switch back to the conversation's own settings or start a new conversation."
        )
        raise IncompatibleThreadError(
            f"This conversation cannot continue with the current inputs ({'; '.join(changes)}). {advice}"
        )


# ----------------------------------------------------------------------------------- graph nodes


def publishable(verdict: dict[str, Any] | None) -> bool:
    """Deterministic gate: a model-submitted answer whose citation checks passed (or that cites nothing)."""
    return (
        bool(verdict)
        and verdict["outcome"] in PUBLISHABLE
        and verdict["citation_state"] in ("verified", "no_citations")
    )


def review_payload(state: ConversationState) -> dict[str, Any]:
    """What the reviewer sees; pure, so the re-executed node on resume rebuilds exactly the same payload."""
    answer, verdict = state["answer"], state["verdict"]
    cited = {c["chunk_id"] for c in answer["citations"]}
    content = {
        "thread_id": state["thread_id"],
        "turn": state["turn"],
        "question": state["question"],
        "candidate": answer,
        "verdict": verdict,
    }
    return content | {
        "review_id": _sha(content),
        "excerpts": [
            {"label": s["label"], "chunk_id": s["chunk_id"], "doc_id": s["doc_id"], "text": s["text"]}
            for s in state["delivered"]
            if s["chunk_id"] in cited
        ],
        "searches": [
            {
                "number": s["number"],
                "query": s["query"],
                "doc_type": s["doc_type"],
                "status": s["status"],
                "delivered": s["delivered"],
            }
            for s in state["searches"]
        ],
        "usage": {
            "llm_calls": state["llm_calls"],
            "tool_calls": state["tool_calls"],
            "input_tokens": state["input_tokens"],
            "output_tokens": state["output_tokens"],
        },
        "config": {k: state["binding"][k] for k in ("retrieval", "agent", "model")},
    }


def _check_decision(decision: HumanDecision, payload: dict[str, Any]) -> None:
    if (decision.thread_id, decision.turn, decision.review_id) != (
        payload["thread_id"],
        payload["turn"],
        payload["review_id"],
    ):
        raise ReviewConflictError("the decision is for a different conversation, turn or review")


def record_run(state: ConversationState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    """Store the turn's complete result once, right after finalize: the same result ``finalize`` checked, plus the
    graph events streamed so far, the retrieval backend and its calls, and the prices the cost estimate used."""
    deps = runtime.context
    r = _with_backend(_result(state, deps, state["termination"], state["error"]), deps.backend)
    r.events = [dict(e) for e in deps.events]
    s = deps.settings
    # ``recorded_at`` and the turn's trace ids let a later review decision report the human waiting time and link
    # its span to this turn (no span stays open while a human decides).
    return {
        "candidate": {
            "result": result_to_json(r),
            "pricing": {"price_in_per_mtok": s.price_in_per_mtok, "price_out_per_mtok": s.price_out_per_mtok},
            "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
            "trace": telemetry.current_ids(),
        },
        "note": f"recorded the candidate ({r.outcome}, citations {r.citation_state})",
    }


def route_review(state: ConversationState) -> str:
    return "human_review" if state["review_mode"] and publishable(state["verdict"]) else "publish"


def human_review(state: ConversationState) -> dict[str, Any]:
    """Pause for a human decision. Nothing happens before ``interrupt``; on resume this node runs again from the
    top, rebuilds the same payload and receives the decision."""
    payload = review_payload(state)
    decision = HumanDecision.model_validate(interrupt(payload))
    _check_decision(decision, payload)
    return {"review": decision.model_dump(), "note": f"human decision: {decision.decision}"}


def publish(state: ConversationState) -> dict[str, Any]:
    """Publication and memory, decided only by the deterministic verdict and (in review mode) the human. Idempotent
    per turn: a turn already in the log is never published or remembered again."""
    if any(r["turn"] == state["turn"] for r in state["turns"]):
        return {"note": f"turn {state['turn']} already has its final status; nothing changed"}
    verdict, review = state["verdict"], state["review"]
    if not publishable(verdict):
        status = "failed"
    elif review is not None:
        status = "approved" if review["decision"] == "approve" else "rejected"
    else:
        status = "completed"
    published = status in PUBLISHED
    history = state["history"]
    if published and verdict["outcome"] == "answered":
        history = remember(history, state["turn"], state["question"], state["answer"]["answer"])
    record = {
        "turn": state["turn"],
        "question": state["question"],
        "status": status,
        "outcome": verdict["outcome"],
        "citation_state": verdict["citation_state"],
        "reviewed": review is not None,
        "reason": (review or {}).get("reason", ""),
    }
    return {
        "history": history,
        "turns": state["turns"] + [record],
        "turn_status": status,
        "note": f"{status}: {'published' if published else 'not published'}; memory {len(history)} item(s)",
    }


def build_conversation_graph(checkpointer: BaseCheckpointSaver | None):
    g = graph_builder(ConversationState)
    g.add_node("record_run", record_run)
    g.add_node("human_review", human_review)
    g.add_node("publish", publish)
    g.add_edge("finalize", "record_run")
    g.add_conditional_edges("record_run", route_review, ["human_review", "publish"])
    g.add_edge("human_review", "publish")
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer)


DRAWING = build_conversation_graph(None)  # for graph views only (no checkpointer)


def turn_result(values: dict[str, Any]) -> LangGraphResult | None:
    """The latest turn's result, restored exactly from its recorded candidate (None if none was recorded)."""
    candidate = values.get("candidate")
    return result_from_json(candidate["result"], LangGraphResult) if candidate else None  # type: ignore[return-value]


# ----------------------------------------------------------------------------------- host operations


def new_thread_id() -> str:
    return uuid.uuid4().hex


def _config(thread_id: str) -> dict[str, Any]:
    if not THREAD_ID.match(thread_id):
        raise ThreadNotFoundError(f"invalid thread id {thread_id!r}")
    return {"configurable": {"thread_id": thread_id}}


def _store_error(exc: sqlite3.Error) -> CheckpointStoreError:
    return CheckpointStoreError(f"checkpoint store failed: {type(exc).__name__}: {exc}")


def _snapshot(graph: Any, thread_id: str) -> Any:
    try:
        return graph.get_state(_config(thread_id))
    except sqlite3.Error as exc:
        raise _store_error(exc) from exc


def _checkpoint_id(snap: Any) -> str:
    return snap.config["configurable"]["checkpoint_id"]


def _require_checkpoint(snap: Any, checkpoint_id: str | None) -> None:
    if checkpoint_id != _checkpoint_id(snap):
        raise StaleCheckpointError(
            "stale action: this conversation has changed since it was shown (checkpoint "
            f"{checkpoint_id} is no longer the latest); reload it and try again"
        )


def _ms(started: float) -> float:
    return round(1000 * (time.perf_counter() - started), 2)


def _turn(graph: Any, thread_id: str, events: list[dict[str, Any]], started: float) -> ThreadTurn:
    """The outcome of a call, read back from the persisted state while the thread's lock is still held."""
    snap = _snapshot(graph, thread_id)
    v = snap.values
    status = "paused" if snap.interrupts else ("interrupted" if v["turn_status"] == "running" else v["turn_status"])
    return ThreadTurn(
        thread_id,
        v["turn"],
        status,
        turn_result(v),
        status in PUBLISHED,
        snap.interrupts[0].value if snap.interrupts else None,
        _checkpoint_id(snap),
        list(v["history"]),
        list(events),
        _ms(started),
    )


def _run(graph: Any, graph_input: Any, thread_id: str, deps: GraphDeps, limit: int, state: dict[str, Any]) -> None:
    config = _config(thread_id) | {"recursion_limit": limit}
    try:
        _, error = stream_graph(graph, graph_input, config, deps, deps.events, state)
        if not error:
            return
        # The recursion backstop fired. Decide from the persisted state, never from what this call expected.
        snap = graph.get_state(_config(thread_id))
        if snap.interrupts or snap.values["turn_status"] != "running":
            return  # the turn already paused or reached its final status in the last allowed step
        if snap.values["verdict"] is None and not snap.values["termination"]:
            # still inside the agent loop: end it as failed; the next step is finalize, never another model call
            graph.update_state(config, {"termination": "recursion_limit", "error": error}, as_node="nudge")
        stream_graph(graph, None, config | {"recursion_limit": RECOVERY_STEPS}, deps, deps.events, snap.values)
    except sqlite3.Error as exc:
        raise _store_error(exc) from exc


def _turn_attributes(turn: ThreadTurn, *args: Any, **kwargs: Any) -> dict[str, Any]:
    r = turn.result
    return {
        "ledgerwizard__turn": turn.turn,
        "ledgerwizard__turn_status": turn.status,
        "ledgerwizard__recorded": turn.recorded,
        "ledgerwizard__published": turn.published,
        "ledgerwizard__outcome": r.outcome if r else None,
        "ledgerwizard__model_calls": r.llm_calls if r else None,
        "error_type": "turn_failed" if turn.status in ("failed", "interrupted") else None,
    }


def _conversation_start(name: str) -> Any:
    return lambda saver, thread_id, *a, **k: {
        "gen_ai__operation__name": "invoke_workflow",
        "gen_ai__conversation__id": thread_id,
        "ledgerwizard__operation": name,
        "ledgerwizard__review_mode": k.get("review"),
    }


@telemetry.instrument("invoke_workflow conversation_turn", start=_conversation_start("turn"), end=_turn_attributes)
def ask_in_thread(
    saver: BaseCheckpointSaver,
    thread_id: str,
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    question: str,
    config: ThreadConfig,
    *,
    new: bool = False,
    checkpoint_id: str | None = None,
    review: bool = False,
    reranker: Reranker | None = None,
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    retrieval_backend: RetrievalBackend | None = None,
    recursion_limit: int | None = None,
) -> ThreadTurn:
    """Run one question as the next turn of a thread. ``new=True`` starts the thread; a follow-up must pass the
    ``checkpoint_id`` the user continued from. With ``review=True`` a publishable answer pauses for a human decision
    (``decide_review``). Raises ``ConversationError`` subclasses when the thread is missing, already exists, has
    moved on, is busy, has a pending review or no longer matches its inputs. A failed retrieval preflight (or a
    retrieval backend serving another configuration) records nothing and returns ``recorded=False``."""
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    if retrieval_backend is not None:  # retrieval (and reranking) runs behind the backend, e.g. an MCP server
        reranker = config.reranker  # type: ignore[assignment]
    elif (reranker.model_name if reranker else None) != config.reranker:
        raise ValueError("the reranker does not match ThreadConfig.reranker")
    if not new and checkpoint_id is None:
        raise ValueError("a follow-up must name the checkpoint the user continued from")
    graph = build_conversation_graph(saver)
    binding = thread_binding(scenario, config, settings)
    with thread_lock(saver, thread_id):
        snap = _snapshot(graph, thread_id)
        exists = bool(snap.values)
        if new and exists:
            raise ConversationError(f"thread {thread_id} already exists")
        if not new and not exists:
            raise ThreadNotFoundError(f"no conversation with thread id {thread_id} (it may have been deleted)")
        if exists:
            _require_checkpoint(snap, checkpoint_id)
            _check_binding(snap.values["binding"], binding)
            if snap.values["turn_status"] == "running":  # paused for review, or stopped mid-turn
                raise ConversationError(
                    "the previous question is awaiting a human decision; approve or reject it first"
                    if snap.interrupts
                    else "the previous turn did not finish; start a new conversation"
                )
        previous = snap.values if exists else {"history": [], "turns": [], "turn": 0}
        if model_client is None and config.generation == "mock":
            model_client = AgenticMockClient(history=previous["history"])  # host-owned memory, handed over
        deps = make_deps(
            client,
            embedder,
            scenario,
            question,
            mode=config.mode,
            reranker=reranker,
            top_k=config.top_k,
            candidates=config.candidates,
            rrf_k=config.rrf_k,
            agent=config.agent,
            generation=config.generation,
            settings=settings,
            model_client=model_client,
            chunking=config.chunking,
            collection=config.collection,
            retrieval_backend=retrieval_backend,
            started=started,
        )
        state = turn_state(task_message(question, deps.doc_types) + history_block(previous["history"]))
        state |= {
            "thread_id": thread_id,
            "question": question,
            "turn": previous["turn"] + 1,
            "model": deps.model,
            "review_mode": review,
            "binding": binding,
            "history": previous["history"],
            "turns": previous["turns"],
            "review": None,
            "turn_status": "running",
            "candidate": None,
        }
        if retrieval_backend is not None:
            error = (
                backend_config_error(
                    retrieval_backend,
                    mode=config.mode,
                    top_k=config.top_k,
                    candidates=config.candidates,
                    rrf_k=config.rrf_k,
                    reranker=config.reranker,
                    chunking=config.chunking,
                    collection=config.collection,
                )
                or retrieval_backend.preflight()
            )
        else:
            error = preflight_error(
                client,
                embedder,
                scenario,
                config.mode,
                config.top_k,
                config.candidates,
                config.rrf_k,
                config.chunking,
                config.collection,
            )
        if error:  # nothing is recorded: no model call, no checkpoint, the turn number is not used
            failed = _with_backend(_result(state, deps, "retrieval_failed", error), retrieval_backend)
            return ThreadTurn(
                thread_id,
                state["turn"],
                "failed",
                failed,
                False,
                checkpoint_id=_checkpoint_id(snap) if exists else "",
                history=list(previous["history"]),
                elapsed_ms=_ms(started),
                recorded=False,
            )
        graph_input = state | {"messages": Overwrite(state["messages"])}  # replace, not append to, the last turn
        _run(graph, graph_input, thread_id, deps, recursion_limit or recursion_backstop(config.agent), state)
        return _turn(graph, thread_id, deps.events, started)


def _no_model_call(_: Any) -> Any:
    raise ConversationError("no model call is allowed while resuming a review")


def _no_search(query: str, doc_type: str | None) -> Any:
    raise ConversationError("no retrieval is allowed while resuming a review")


@telemetry.instrument("human_review decision", start=_conversation_start("review_decision"), end=_turn_attributes)
def decide_review(
    saver: BaseCheckpointSaver,
    thread_id: str,
    scenario: Scenario,
    decision: Any,
    *,
    checkpoint_id: str,
    settings: Settings | None = None,
) -> ThreadTurn:
    """Resume a paused turn with a human decision. ``checkpoint_id`` is the checkpoint the reviewer saw; a decision
    for any other checkpoint, review, thread or turn is refused, as is a second decision. Uses the thread's own
    recorded configuration (a decision makes no model call and no search), and still requires the scenario,
    documents, context and state format to match. The resumed nodes get services that refuse model calls and
    retrieval: approval only publishes what was already validated."""
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    try:
        decision = HumanDecision.model_validate(decision)
    except ValidationError as exc:
        raise ReviewConflictError(f"invalid decision: {exc.errors(include_url=False)[0]['msg']}") from exc
    graph = build_conversation_graph(saver)
    with thread_lock(saver, thread_id):
        snap = _snapshot(graph, thread_id)
        if not snap.values:
            raise ThreadNotFoundError(f"no conversation with thread id {thread_id} (it may have been deleted)")
        _check_binding(snap.values["binding"], source_binding(scenario), SOURCE_FIELDS)
        if not snap.interrupts:
            raise ReviewConflictError("no review is pending in this conversation (already decided, or never requested)")
        _require_checkpoint(snap, checkpoint_id)
        _check_decision(decision, snap.interrupts[0].value)
        state, b = snap.values, snap.values["binding"]
        if telemetry.enabled():  # the decision is its own span, linked to the turn that paused
            _trace_review(state.get("candidate") or {}, decision.decision)
        agent = AgentConfig(**b["agent"])
        deps = GraphDeps(
            state["question"],
            scenario,
            sorted({d.doc_type for d in scenario.documents if d.doc_type}),
            agent,
            {k: b["retrieval"][k] for k in ("mode", "top_k", "candidates", "rrf_k", "reranker")},
            _no_search,
            RunnableLambda(_no_model_call),
            settings,
            b["model"]["generation"],
            state["model"],
            started,
        )
        _run(graph, Command(resume=decision.model_dump()), thread_id, deps, recursion_backstop(agent), state)
        return _turn(graph, thread_id, deps.events, started)


def _trace_review(candidate: dict[str, Any], verdict: str) -> None:
    """Attributes of a review-decision span: the decision, the human waiting time (from recording the candidate to
    this decision) and the original execution time, kept apart from the review's own duration."""
    current = telemetry.current_span()
    telemetry.add_link(current, candidate.get("trace"), ledgerwizard__link="paused_turn")
    waiting_ms = None
    if candidate.get("recorded_at"):
        waiting_ms = round(
            (dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(candidate["recorded_at"])).total_seconds() * 1000, 1
        )
    original = (candidate.get("result") or {}).get("timings_ms", {})
    telemetry.set_attributes(
        current,
        ledgerwizard__review__decision=verdict,
        ledgerwizard__review__waiting_ms=waiting_ms,
        ledgerwizard__original__total_ms=original.get("total"),
        ledgerwizard__original__generation_ms=original.get("generation"),
    )


def thread_info(saver: BaseCheckpointSaver, thread_id: str) -> ThreadInfo:
    graph = build_conversation_graph(saver)
    snap = _snapshot(graph, thread_id)
    if not snap.values:
        raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
    v = snap.values
    status = "paused" if snap.interrupts else ("interrupted" if v["turn_status"] == "running" else v["turn_status"])
    return ThreadInfo(
        thread_id,
        v["binding"]["scenario"],
        status,
        v["turn"],
        v["question"],
        _checkpoint_id(snap),
        sum(1 for _ in saver.list(_config(thread_id))),
        snap.created_at,
        list(v["history"]),
        list(v["turns"]),
        snap.interrupts[0].value if snap.interrupts else None,
        turn_result(v),
        {k: v["binding"][k] for k in ("retrieval", "agent", "model")},
    )


def list_threads(saver: BaseCheckpointSaver, scenario: str | None = None) -> list[ThreadInfo]:
    """Every stored conversation (optionally of one scenario), most recently updated first."""
    ids = dict.fromkeys(t.config["configurable"]["thread_id"] for t in saver.list(None))
    infos = [thread_info(saver, i) for i in ids if THREAD_ID.match(i)]
    return sorted((i for i in infos if scenario in (None, i.scenario)), key=lambda i: i.updated_at, reverse=True)


def delete_thread(saver: BaseCheckpointSaver, thread_id: str, *, checkpoint_id: str) -> None:
    """Delete a conversation and all its checkpoints, if it is still at the checkpoint the user saw. SQLite deletes
    the rows; freed pages and journal files may still hold the content until they are overwritten."""
    with thread_lock(saver, thread_id):
        latest = saver.get_tuple(_config(thread_id))
        if not latest:
            raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
        if latest.config["configurable"]["checkpoint_id"] != checkpoint_id:
            raise StaleCheckpointError(
                "stale action: this conversation has changed since it was shown; reload it before deleting"
            )
        saver.delete_thread(thread_id)
