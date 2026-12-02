"""Stateful LangGraph Agentic RAG: thread-scoped memory, durable checkpoints and human review (opt-in).

The stateless pipeline (``langgraph_agentic.ask_langgraph``) stays the default and the evaluation reference. This
module compiles the same agent nodes with two more and a checkpointer::

    ... → finalize ─(publishable candidate, review mode)→ human_review ── interrupt() … Command(resume=decision)
               └──────────────────────────────────────────────┴──→ publish → END

* **Thread** = one conversation, identified by a host-generated ``thread_id`` and bound to one scenario and one
  configuration (``binding``: scenario, document and context fingerprints, retrieval, agent and model settings,
  state format). Every continue and resume recomputes the binding and refuses a thread whose inputs changed.
* **Checkpoints**: LangGraph writes one after every node (``SqliteSaver``; ``InMemorySaver`` in tests). The state is
  JSON-compatible plus LangChain messages, stored with a restricted serializer (no pickle; see ``open_store``).
  Runtime services (model chain, retrieval, MCP connection) live in ``GraphDeps``, never in a checkpoint.
* **Turn** = one question. A new turn resets everything that belongs to a question (messages, searches, evidence,
  counters, usage, answer, verdict) and keeps only ``binding``, ``history`` and the ``turns`` log. Earlier excerpts
  and citations are therefore never citable again; the model must retrieve evidence for each question.
* **Memory** (``history``): the last ``MEMORY_TURNS`` published, answered question/answer pairs, clipped and capped at
  ``MEMORY_CHARS`` (deterministic; no summarization, no vectors, no cross-thread store). It is appended to the task
  message under ``HISTORY_HEADER`` as context, explicitly not evidence. Rejected, failed and withheld answers never
  enter it.
* **Human review**: ``human_review`` runs only for a publishable candidate (submitted, citations verified or none,
  after the deterministic checks) and pauses with ``interrupt(payload)``. ``decide_review`` validates a typed
  ``HumanDecision`` against the pending review (thread, review id, turn, checkpoint) and resumes with
  ``Command(resume=...)``: no model call, no retrieval, no MCP server. Approval publishes and updates memory once;
  rejection withholds the answer and records the reason. The model has no tool that can produce a decision.
* Turn status: ``paused`` (review pending), ``approved``, ``rejected``, ``failed`` (nothing publishable) or
  ``completed`` (published without review).

Single-user local demo: the SQLite file is trusted local data (see docs/MEMORY_HITL.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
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
from langgraph.types import Command, Overwrite, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient

from ledger_wizard.agent.llm import ModelClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.agentic import HISTORY_HEADER, AgentConfig, preflight_error, task_message
from ledger_wizard.rag.langgraph_agentic import (
    AgentState,
    GraphDeps,
    LangGraphResult,
    RetrievalBackend,
    _result,
    _with_backend,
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

STATE_FORMAT = "ledgerwizard.conversation/1"  # bump when the checkpointed state changes shape
DB_ENV = "LEDGERWIZARD_MEMORY_DB"
MEMORY_TURNS = 4  # published question/answer pairs kept
MEMORY_QUESTION_CHARS = 300
MEMORY_ANSWER_CHARS = 600
MEMORY_CHARS = 3_000  # cap on the serialized history; the oldest pairs are dropped first
PUBLISHABLE = ("answered", "insufficient_evidence", "conflicting_evidence")
THREAD_ID = re.compile(r"^[0-9a-f]{32}$")
TurnStatus = Literal["paused", "approved", "rejected", "failed", "completed"]


class ConversationError(Exception):
    """A conversation operation was refused; nothing was changed."""


class ThreadNotFoundError(ConversationError):
    pass


class IncompatibleThreadError(ConversationError):
    pass


class ReviewConflictError(ConversationError):
    pass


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
    result: LangGraphResult  # the candidate (paused) or the final result of the turn
    published: bool
    review: dict[str, Any] | None = None  # the pending review payload (paused only)
    checkpoint_id: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)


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


# ----------------------------------------------------------------------------------- storage


def default_db_path() -> Path:
    """``LEDGERWIZARD_MEMORY_DB`` or ``~/.ledgerwizard/memory/conversations.sqlite`` (outside Git)."""
    return Path(os.environ.get(DB_ENV) or Path.home() / ".ledgerwizard" / "memory" / "conversations.sqlite")


def strict_serde() -> JsonPlusSerializer:
    """LangGraph's serializer without the pickle fallback and without extra msgpack modules: JSON-like values and
    LangChain messages round-trip; any other object type is not reconstructed."""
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


# ----------------------------------------------------------------------------------- memory and binding


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def remember(history: list[dict[str, Any]], turn: int, question: str, answer: str) -> list[dict[str, Any]]:
    """Append one published answer and apply the bounds: last ``MEMORY_TURNS`` pairs, clipped, ``MEMORY_CHARS``."""
    items = (history + [{"turn": turn, "question": _clip(question, MEMORY_QUESTION_CHARS),
                         "answer": _clip(answer, MEMORY_ANSWER_CHARS)}])[-MEMORY_TURNS:]
    while len(json.dumps(items, ensure_ascii=False)) > MEMORY_CHARS:
        items = items[1:]
    return items


def history_block(history: list[dict[str, Any]]) -> str:
    """The memory as the model sees it, after the unchanged task message ('' when there is none)."""
    return f"\n\n{HISTORY_HEADER}{json.dumps(history, ensure_ascii=False, indent=1)}" if history else ""


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def thread_binding(scenario: Scenario, config: ThreadConfig, settings: Settings) -> dict[str, Any]:
    """What a thread's checkpoints are only valid for; recomputed and compared before every continue and resume."""
    return {
        "state_format": STATE_FORMAT, "scenario": scenario.name,
        "documents": _sha([[d.doc_id, d.doc_type, d.text] for d in scenario.documents]),
        "context": _sha(scenario.context.model_dump(mode="json")),
        "retrieval": {"mode": config.mode, "top_k": config.top_k, "candidates": config.candidates,
                      "rrf_k": config.rrf_k, "reranker": config.reranker, "chunking": asdict(config.chunking),
                      "collection": config.collection},
        "agent": asdict(config.agent),
        "model": {"generation": config.generation, "model": settings.model, "max_tokens": settings.max_tokens,
                  "thinking": settings.thinking, "effort": settings.effort},
    }


def _check_binding(stored: dict[str, Any], current: dict[str, Any]) -> None:
    changed = sorted(k for k in current.keys() | stored.keys() if stored.get(k) != current.get(k))
    if changed:
        raise IncompatibleThreadError(
            f"this conversation was started with different inputs ({', '.join(changed)} changed); start a new one")


# ----------------------------------------------------------------------------------- graph nodes


def publishable(verdict: dict[str, Any] | None) -> bool:
    """Deterministic gate: a model-submitted answer whose citation checks passed (or that cites nothing)."""
    return bool(verdict) and verdict["outcome"] in PUBLISHABLE and verdict["citation_state"] in ("verified",
                                                                                               "no_citations")


def review_payload(state: ConversationState) -> dict[str, Any]:
    """What the reviewer sees; pure, so the re-executed node on resume rebuilds exactly the same payload."""
    answer, verdict = state["answer"], state["verdict"]
    cited = {c["chunk_id"] for c in answer["citations"]}
    content = {"thread_id": state["thread_id"], "turn": state["turn"], "question": state["question"],
               "candidate": answer, "verdict": verdict}
    return content | {
        "review_id": _sha(content),
        "excerpts": [{"label": s["label"], "chunk_id": s["chunk_id"], "doc_id": s["doc_id"], "text": s["text"]}
                     for s in state["delivered"] if s["chunk_id"] in cited],
        "searches": [{"number": s["number"], "query": s["query"], "doc_type": s["doc_type"], "status": s["status"],
                      "delivered": s["delivered"]} for s in state["searches"]],
        "usage": {"llm_calls": state["llm_calls"], "tool_calls": state["tool_calls"],
                  "input_tokens": state["input_tokens"], "output_tokens": state["output_tokens"]},
    }


def _check_decision(decision: HumanDecision, payload: dict[str, Any]) -> None:
    if (decision.thread_id, decision.turn, decision.review_id) != (payload["thread_id"], payload["turn"],
                                                                    payload["review_id"]):
        raise ReviewConflictError("the decision is for a different conversation, turn or review")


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
    """Publication and memory, decided only by the deterministic verdict and (in review mode) the human."""
    verdict, review = state["verdict"], state["review"]
    if not publishable(verdict):
        status = "failed"
    elif review is not None:
        status = "approved" if review["decision"] == "approve" else "rejected"
    else:
        status = "completed"
    published = status in ("approved", "completed")
    history = state["history"]
    if published and verdict["outcome"] == "answered":
        history = remember(history, state["turn"], state["question"], state["answer"]["answer"])
    record = {"turn": state["turn"], "question": state["question"], "status": status, "outcome": verdict["outcome"],
              "citation_state": verdict["citation_state"], "reviewed": review is not None,
              "reason": (review or {}).get("reason", "")}
    return {"history": history, "turns": state["turns"] + [record], "turn_status": status,
            "note": f"{status}: {'published' if published else 'not published'}; memory {len(history)} item(s)"}


def build_conversation_graph(checkpointer: BaseCheckpointSaver):
    g = graph_builder(ConversationState)
    g.add_node("human_review", human_review)
    g.add_node("publish", publish)
    g.add_conditional_edges("finalize", route_review, ["human_review", "publish"])
    g.add_edge("human_review", "publish")
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer)


# ----------------------------------------------------------------------------------- host operations


def new_thread_id() -> str:
    return uuid.uuid4().hex


def _config(thread_id: str) -> dict[str, Any]:
    if not THREAD_ID.match(thread_id):
        raise ThreadNotFoundError(f"invalid thread id {thread_id!r}")
    return {"configurable": {"thread_id": thread_id}}


def _snapshot(graph: Any, thread_id: str) -> Any:
    try:
        return graph.get_state(_config(thread_id))
    except sqlite3.Error as exc:
        raise CheckpointStoreError(f"checkpoint store failed: {type(exc).__name__}: {exc}") from exc


def _turn(graph: Any, thread_id: str, deps: GraphDeps, events: list[dict[str, Any]],
          backend: RetrievalBackend | None) -> ThreadTurn:
    snap = _snapshot(graph, thread_id)
    state = snap.values
    if snap.interrupts:
        status, review = "paused", snap.interrupts[0].value
    else:
        status, review = state["turn_status"], None
    result = _result(state, deps, state["termination"], state["error"])
    result.events = events
    return ThreadTurn(thread_id, state["turn"], status, _with_backend(result, backend),
                      status in ("approved", "completed"), review, snap.config["configurable"]["checkpoint_id"],
                      list(state["history"]))


def _run(graph: Any, graph_input: Any, thread_id: str, deps: GraphDeps, limit: int, events: list[dict[str, Any]],
         state: dict[str, Any]) -> None:
    config = _config(thread_id) | {"recursion_limit": limit}
    try:
        state, error = stream_graph(graph, graph_input, config, deps, events, state)
        if error:  # end the turn through the normal path: finalize, then publish as failed
            graph.update_state(config, {"termination": "recursion_limit", "error": error}, as_node="nudge")
            stream_graph(graph, None, config, deps, events, state)
    except sqlite3.Error as exc:
        raise CheckpointStoreError(f"checkpoint store failed: {type(exc).__name__}: {exc}") from exc


def ask_in_thread(
    saver: BaseCheckpointSaver, thread_id: str, client: QdrantClient, embedder: Embedder, scenario: Scenario,
    question: str, config: ThreadConfig, *, new: bool = False, review: bool = False,
    reranker: Reranker | None = None, settings: Settings | None = None, model_client: ModelClient | None = None,
    retrieval_backend: RetrievalBackend | None = None, recursion_limit: int | None = None,
) -> ThreadTurn:
    """Run one question as the next turn of a thread (``new=True`` starts the thread). With ``review=True`` a
    publishable answer pauses for a human decision (``decide_review``). Raises ``ConversationError`` subclasses
    when the thread is missing, already exists, has a pending review or no longer matches its inputs."""
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    if retrieval_backend is not None:  # retrieval (and reranking) runs behind the backend, e.g. an MCP server
        reranker = config.reranker  # type: ignore[assignment]
    elif (reranker.model_name if reranker else None) != config.reranker:
        raise ValueError("the reranker does not match ThreadConfig.reranker")
    graph = build_conversation_graph(saver)
    binding = thread_binding(scenario, config, settings)
    snap = _snapshot(graph, thread_id)
    exists = bool(snap.values)
    if new and exists:
        raise ConversationError(f"thread {thread_id} already exists")
    if not new and not exists:
        raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
    if exists:
        _check_binding(snap.values["binding"], binding)
        if snap.values["turn_status"] == "running":  # paused for review, or stopped mid-turn (e.g. a store failure)
            raise ConversationError("the previous question is awaiting a human decision; approve or reject it first"
                                    if snap.interrupts else "the previous turn did not finish; start a new conversation")
    previous = snap.values if exists else {"history": [], "turns": [], "turn": 0}
    deps = make_deps(client, embedder, scenario, question, mode=config.mode, reranker=reranker, top_k=config.top_k,
                     candidates=config.candidates, rrf_k=config.rrf_k, agent=config.agent,
                     generation=config.generation, settings=settings, model_client=model_client,
                     chunking=config.chunking, collection=config.collection, retrieval_backend=retrieval_backend,
                     started=started)
    state = turn_state(task_message(question, deps.doc_types) + history_block(previous["history"]))
    state |= {"thread_id": thread_id, "question": question, "turn": previous["turn"] + 1, "model": deps.model, "review_mode": review, "binding": binding,
              "history": previous["history"], "turns": previous["turns"], "review": None, "turn_status": "running"}
    error = (retrieval_backend.preflight() if retrieval_backend else
             preflight_error(client, embedder, scenario, config.mode, config.top_k, config.candidates, config.rrf_k,
                             config.chunking, config.collection))
    if error:  # nothing is recorded: no model call, no checkpoint, the turn number is not used
        return ThreadTurn(thread_id, state["turn"], "failed",
                          _with_backend(_result(state, deps, "retrieval_failed", error), retrieval_backend), False,
                          history=list(previous["history"]))
    events: list[dict[str, Any]] = []
    graph_input = state | {"messages": Overwrite(state["messages"])}  # replace, not append to, the last turn
    _run(graph, graph_input, thread_id, deps, recursion_limit or recursion_backstop(config.agent), events, state)
    return _turn(graph, thread_id, deps, events, retrieval_backend)


def _no_model_call(_: Any) -> Any:
    raise ConversationError("no model call is allowed while resuming a review")


def _no_search(query: str, doc_type: str | None) -> Any:
    raise ConversationError("no retrieval is allowed while resuming a review")


def decide_review(
    saver: BaseCheckpointSaver, thread_id: str, scenario: Scenario, config: ThreadConfig, decision: Any, *,
    checkpoint_id: str, settings: Settings | None = None,
) -> ThreadTurn:
    """Resume a paused turn with a human decision. ``checkpoint_id`` is the checkpoint the reviewer saw; a decision
    for any other checkpoint, review, thread or turn is refused, as is a second decision. The resumed nodes get
    services that refuse model calls and retrieval: approval only publishes what was already validated."""
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    try:
        decision = HumanDecision.model_validate(decision)
    except ValidationError as exc:
        raise ReviewConflictError(f"invalid decision: {exc.errors(include_url=False)[0]['msg']}") from exc
    graph = build_conversation_graph(saver)
    snap = _snapshot(graph, thread_id)
    if not snap.values:
        raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
    _check_binding(snap.values["binding"], thread_binding(scenario, config, settings))
    if not snap.interrupts:
        raise ReviewConflictError("no review is pending in this conversation (already decided, or never requested)")
    if snap.config["configurable"]["checkpoint_id"] != checkpoint_id:
        raise ReviewConflictError("stale decision: the conversation has moved on since this review was shown")
    _check_decision(decision, snap.interrupts[0].value)
    state = snap.values
    deps = GraphDeps(state["question"], scenario, sorted({d.doc_type for d in scenario.documents if d.doc_type}),
                     config.agent, dict(mode=config.mode, top_k=config.top_k, candidates=config.candidates,
                                        rrf_k=config.rrf_k, reranker=config.reranker),
                     _no_search, RunnableLambda(_no_model_call), settings, config.generation, state["model"], started)
    events: list[dict[str, Any]] = []
    _run(graph, Command(resume=decision.model_dump()), thread_id, deps, recursion_backstop(config.agent), events,
         state)
    return _turn(graph, thread_id, deps, events, None)


def thread_info(saver: BaseCheckpointSaver, thread_id: str) -> ThreadInfo:
    graph = build_conversation_graph(saver)
    snap = _snapshot(graph, thread_id)
    if not snap.values:
        raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
    v = snap.values
    status = "paused" if snap.interrupts else ("interrupted" if v["turn_status"] == "running" else v["turn_status"])
    return ThreadInfo(thread_id, v["binding"]["scenario"], status, v["turn"], v["question"],
                      snap.config["configurable"]["checkpoint_id"], sum(1 for _ in saver.list(_config(thread_id))),
                      snap.created_at, list(v["history"]), list(v["turns"]),
                      snap.interrupts[0].value if snap.interrupts else None)


def list_threads(saver: BaseCheckpointSaver, scenario: str | None = None) -> list[ThreadInfo]:
    """Every stored conversation (optionally of one scenario), most recently updated first."""
    ids = dict.fromkeys(t.config["configurable"]["thread_id"] for t in saver.list(None))
    infos = [thread_info(saver, i) for i in ids if THREAD_ID.match(i)]
    return sorted((i for i in infos if scenario in (None, i.scenario)), key=lambda i: i.updated_at, reverse=True)


def delete_thread(saver: BaseCheckpointSaver, thread_id: str) -> None:
    """Delete a conversation and all its checkpoints."""
    if not saver.get_tuple(_config(thread_id)):
        raise ThreadNotFoundError(f"no conversation with thread id {thread_id}")
    saver.delete_thread(thread_id)
