"""Agentic RAG as an explicit LangGraph ``StateGraph`` (framework-based alternative to ``rag/agentic.py``).

The native loop in ``agentic.py`` stays the reference. This module expresses the same algorithm as a graph. Before
the graph starts, ``ask_langgraph`` runs the shared retrieval preflight (settings, index presence, compatibility,
freshness); if it fails, the result is ``retrieval_failed`` with no model call and no node run.

    START → check_limits ─(limit hit)──────────────────────────────────────────────→ finalize → END
                 │ (ok)
                 ▼
            call_model ─(API error / cut off / malformed tool call)─────────────────→ finalize
                 │ route_tool_calls (conditional edge)
                 ├─ no tool call ──→ nudge ──(second time)───────────────────────→ finalize
                 ├─ search + submit in one turn → reject_mixed_turn ───→ check_limits
                 ├─ submit_answer ─→ accept_answer ─(valid)──────────────────────→ finalize
                 └─ searches ──────→ run_searches ─(retrieval failed)────────────→ finalize
                                        (otherwise, and after an invalid answer) → check_limits

* **State** (``AgentState``): the conversation as LangChain messages, the search timeline, delivered and pending
  evidence, counters, usage, the termination reason and the last node's ``note``, all as JSON-compatible values
  (``graph_state``), so the stateful mode (``conversation.py``) can checkpoint it. Nodes return partial updates;
  ``messages`` uses the ``add_messages`` reducer, every other key is replaced. The event log is not part of the
  state: ``ask_langgraph`` builds it from the stream.
* **Runtime context** (``GraphDeps``): the scenario, limits, retrieval services and the LCEL model chain. They are
  configuration, passed with ``context=`` and never written by nodes.
* **Reused, not re-implemented:** one ``search_documents`` call is executed by ``agentic.execute_search`` (argument
  validation, scenario-scoped retrieval with the freshness and compatibility checks, repeated-query detection,
  search limits, deduplication, whole chunks, the cumulative evidence budget, pending evidence); answers are
  validated by ``agentic.validate_answer``; the outcome and citation checks come from ``agentic.finalize``.
* **Limits** are the application's (``AgentConfig``) and are checked in ``check_limits``; LangGraph's
  ``recursion_limit`` is only a backstop. Tool calls of one turn run sequentially inside one node (no fan-out),
  so the cumulative evidence is never mutated in parallel.
* **Events** come from LangGraph's own per-node update stream (``stream_mode="updates"``): the node name as
  LangGraph reports it, plus that node's ``note``. They show which node ran and what it did; they are not the
  model's reasoning, which is neither available nor shown.
* A response with ``invalid_tool_calls`` (arguments LangChain could not parse) ends the run as ``invalid_tool_call``;
  none of that turn's calls run.
* LangSmith tracing is switched off for every run (``tracing_context(enabled=False)``).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import Runnable
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langsmith import tracing_context
from qdrant_client import QdrantClient

from ledger_wizard import telemetry
from ledger_wizard.agent.llm import ModelClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.agentic import (
    ALREADY_ANSWERED,
    LAST_TURN,
    MIXED_TURN,
    NUDGE,
    REFUSAL,
    SEARCH_TOOL_NAME,
    AgentConfig,
    AgenticMockClient,
    AgenticResult,
    Search,
    execute_search,
    finalize,
    local_search,
    preflight_error,
    record_search,
    task_message,
    thinking_error,
    unknown_tool,
    validate_answer,
)
from ledger_wizard.rag.context import ContextPack
from ledger_wizard.rag.generation import TOOL_NAME, RagAnswer
from ledger_wizard.rag.graph_state import (
    hit_from_json,
    hit_to_json,
    search_from_json,
    search_to_json,
    seen_from_json,
    seen_to_json,
    source_from_json,
    source_to_json,
)
from ledger_wizard.rag.langchain_model import agent_chain, chat_model, tool_message
from ledger_wizard.rag.pipeline import Generation, GenerationInfo
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.rerank import Reranker
from ledger_wizard.retrieval.store import COLLECTION


class AgentState(TypedDict):
    """Checkpointable state: LangChain messages plus JSON-compatible values only (see ``graph_state``)."""

    messages: Annotated[list[AnyMessage], add_messages]
    searches: list[dict[str, Any]]  # SearchRecord as JSON
    delivered: list[dict[str, Any]]  # ContextSource as JSON: evidence the model has received (citable)
    pending: list[dict[str, Any]]  # ContextSource as JSON: in tool results not yet sent
    seen: dict[str, int]  # JSON-encoded normalized [query, doc_type] -> search number
    hits: list[dict[str, Any]]  # RankedHit as JSON
    answer: dict[str, Any] | None  # RagAnswer as JSON
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    retrieval_ms: float
    stop_reason: str | None
    nudged: bool
    termination: str
    error: str
    note: str  # what the last node did (for the event log)
    verdict: dict[str, Any] | None  # set by finalize: outcome and citation checks, as JSON


class RetrievalBackend(Protocol):
    """A non-default implementation of the retrieval boundary (e.g. MCP): search, preflight, a call log and the
    retrieval configuration it serves (``expected``: mode, top_k, candidates, rrf_k, reranker, index)."""

    name: str
    calls: list[dict[str, Any]]
    expected: Any

    def search(self, query: str, doc_type: str | None) -> Any: ...
    def preflight(self) -> str: ...


@dataclass(frozen=True)
class GraphDeps:
    """Runtime context: configuration and services, read by nodes, never part of the mutable state."""

    question: str
    scenario: Scenario
    doc_types: list[str]
    agent: AgentConfig
    retrieval: dict[str, Any]  # the configuration (mode, top_k, candidates, rrf_k, reranker), for the result
    search: Search  # the retrieval boundary: local retrieval or an MCP client
    chain: Runnable
    settings: Settings
    generation: Generation
    model: str
    started: float
    backend: Any = None  # the RetrievalBackend object, if not in-process retrieval (for its name and call log)
    events: list[dict[str, Any]] = field(default_factory=list)  # node events of this invocation, appended as streamed


@dataclass
class LangGraphResult(AgenticResult):
    """An ``AgenticResult`` (same fields, grading and display) plus the graph's node execution events."""

    pipeline: str = "langgraph"
    events: list[dict[str, Any]] = field(default_factory=list)
    retrieval_backend: str = "local"  # "local" (in-process) or "mcp (stdio)"
    backend_calls: list[dict[str, Any]] = field(default_factory=list)  # MCP tool invocations, when MCP is used


def _scratch(state: AgentState, deps: GraphDeps) -> AgenticResult:
    """A short-lived view of the state in the shape the shared search executor reads and updates."""
    return AgenticResult(
        question="",
        scenario=deps.scenario.name,
        mode=deps.retrieval["mode"],
        reranked=False,
        outcome="",
        decided_by="error",
        searches=[search_from_json(s) for s in state["searches"]],
        llm_calls=state["llm_calls"],
        undelivered=[source_from_json(s) for s in state["pending"]],
        generation=GenerationInfo(
            mode=deps.generation,
            model=deps.model,
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
        ),
    )


def _with_last_turn(messages: list[AnyMessage], state: AgentState, deps: GraphDeps) -> list[AnyMessage]:
    if state["llm_calls"] == deps.agent.max_llm_calls - 1:
        messages.append(HumanMessage(LAST_TURN))  # merged into the same user turn as the tool results
    return messages


# ----------------------------------------------------------------------------------------------- nodes


def check_limits(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    agent = runtime.context.agent
    if state["llm_calls"] >= agent.max_llm_calls:
        return {"termination": "max_llm_calls", "note": f"model call limit {agent.max_llm_calls} reached"}
    if state["input_tokens"] + state["output_tokens"] >= agent.token_budget:
        return {"termination": "token_budget", "note": f"API token budget {agent.token_budget:,} reached"}
    return {
        "note": f"within limits: {state['llm_calls']}/{agent.max_llm_calls} calls, "
        f"{state['input_tokens'] + state['output_tokens']:,}/{agent.token_budget:,} tokens"
    }


def call_model(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        deps = runtime.context
        with telemetry.chat_span(deps.model, deps.generation) as chat:
            ai: AIMessage = deps.chain.invoke({"messages": state["messages"]})
            usage_ = ai.usage_metadata or {}
            telemetry.set_attributes(
                chat,
                gen_ai__usage__input_tokens=usage_.get("input_tokens"),
                gen_ai__usage__output_tokens=usage_.get("output_tokens"),
                gen_ai__response__finish_reasons=[ai.response_metadata.get("stop_reason")],
            )
    except Exception as exc:
        error = f"generation failed: {type(exc).__name__}: {exc}"
        return {"termination": "api_error", "error": error, "note": error}
    usage = ai.usage_metadata or {}
    stop = ai.response_metadata.get("stop_reason")
    update: dict[str, Any] = {
        "messages": [ai],
        "llm_calls": state["llm_calls"] + 1,
        "stop_reason": stop,
        "input_tokens": state["input_tokens"] + usage.get("input_tokens", 0),
        "output_tokens": state["output_tokens"] + usage.get("output_tokens", 0),
        "latency_ms": round(state["latency_ms"] + 1000 * (time.perf_counter() - started), 2),
        # the request carrying the pending tool results succeeded: that evidence is now delivered
        "delivered": state["delivered"] + state["pending"],
        "pending": [],
        "note": (
            f"model call {state['llm_calls'] + 1}: stop {stop}, tool calls "
            f"{[c['name'] for c in ai.tool_calls] or 'none'}, delivered {len(state['pending'])} pending excerpt(s)"
        ),
    }
    if stop == "max_tokens":
        update |= {"termination": "max_tokens", "error": "generation failed: a response was cut off at max_tokens"}
    elif stop == "refusal":  # terminal, as in the native loop: no nudge, no further paid call
        update |= {"termination": "refusal", "error": REFUSAL}
    elif ai.invalid_tool_calls:  # LangChain could not parse a tool call: run none of the turn's calls
        bad = "; ".join(f"{c.get('name')!r}: {c.get('error') or 'unparsable arguments'}" for c in ai.invalid_tool_calls)
        update |= {"termination": "invalid_tool_call", "error": f"generation failed: malformed tool call(s): {bad}"}
    return update


def route_tool_calls(state: AgentState) -> str:
    """Conditional edge after the model: validate the turn's shape and choose the node that handles it."""
    if state["termination"]:
        return "finalize"
    names = {c["name"] for c in state["messages"][-1].tool_calls}
    if not names:
        return "nudge"
    if {TOOL_NAME, SEARCH_TOOL_NAME} <= names:
        return "reject_mixed_turn"
    return "accept_answer" if TOOL_NAME in names else "run_searches"


def nudge(state: AgentState) -> dict[str, Any]:
    if state["nudged"]:
        error = "generation failed: the model stopped without submitting an answer"
        return {"termination": "no_tool_call", "error": error, "note": error}
    return {"messages": [HumanMessage(NUDGE)], "nudged": True, "note": "no tool call: asked once to search or answer"}


def reject_mixed_turn(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    deps, calls = runtime.context, state["messages"][-1].tool_calls
    run = _scratch(state, deps)
    for c in calls:
        if c["name"] == SEARCH_TOOL_NAME:
            record_search(c["args"], run, "rejected", MIXED_TURN)
    messages = _with_last_turn([tool_message(c["id"], MIXED_TURN, True) for c in calls], state, deps)
    return {
        "messages": messages,
        "searches": [search_to_json(s) for s in run.searches],
        "tool_calls": state["tool_calls"] + len(calls),
        "note": f"rejected a turn combining search and submit ({len(calls)} call(s)); nothing ran",
    }


def accept_answer(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    calls, answer, results = state["messages"][-1].tool_calls, None, []
    for c in calls:
        if answer is not None:
            results.append(tool_message(c["id"], ALREADY_ANSWERED, True))
        elif c["name"] == TOOL_NAME:
            answer, text = validate_answer(c["args"])
            results.append(tool_message(c["id"], text, answer is None))
        else:
            results.append(tool_message(c["id"], unknown_tool(c["name"]), True))
    update: dict[str, Any] = {
        "tool_calls": state["tool_calls"] + len(calls),
        "answer": answer.model_dump() if answer else None,
    }
    if answer is not None:
        return update | {"termination": "submitted", "note": f"answer accepted: {answer.status}"}
    return update | {
        "messages": _with_last_turn(results, state, runtime.context),
        "note": "invalid submit_answer input returned to the model",
    }


def run_searches(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    deps, calls = runtime.context, state["messages"][-1].tool_calls
    run, seen, results = _scratch(state, deps), seen_from_json(state["seen"]), []
    hits = [hit_from_json(h) for h in state["hits"]]
    delivered = [source_from_json(s) for s in state["delivered"]]
    pack = ContextPack(
        sources=delivered, budget=deps.agent.context_budget, estimated_tokens=sum(s.estimated_tokens for s in delivered)
    )
    started, processed = time.perf_counter(), 0
    for c in calls:
        processed += 1  # as in the native loop, calls after a retrieval failure are not counted
        if c["name"] != SEARCH_TOOL_NAME:
            results.append(tool_message(c["id"], unknown_tool(c["name"]), True))
            continue
        content, is_error = execute_search(
            c["args"], run, seen, deps.scenario, deps.doc_types, pack, hits, deps.agent, deps.search
        )
        if content is None:  # retrieval failed: stop without sending the results
            break
        results.append(tool_message(c["id"], content, is_error))
    new = run.searches[len(state["searches"]) :]
    update: dict[str, Any] = {
        "searches": [search_to_json(s) for s in run.searches],
        "pending": [source_to_json(s) for s in run.undelivered],
        "seen": seen_to_json(seen),
        "hits": [hit_to_json(h) for h in hits],
        "tool_calls": state["tool_calls"] + processed,
        "retrieval_ms": round(state["retrieval_ms"] + 1000 * (time.perf_counter() - started), 2),
        "note": "; ".join(
            f"#{s.number} {s.status} {s.query!r} (filter {s.doc_type}): new {s.delivered}, already {s.already_provided}"
            for s in new
        )
        or "no search call (unknown tools only)",
    }
    if run.termination == "retrieval_failed":
        return update | {"termination": "retrieval_failed", "error": run.error}
    return update | {"messages": _with_last_turn(results, state, deps)}


def finish(state: AgentState, runtime: Runtime[GraphDeps]) -> dict[str, Any]:
    """Termination and citation validation with the shared finalizer; the verdict is stored as JSON."""
    r = _result(state, runtime.context, state["termination"], state["error"])
    verdict = {
        "outcome": r.outcome,
        "decided_by": r.decided_by,
        "citation_state": r.citation_state,
        "citations": [dataclasses.asdict(c) for c in r.citations],
        "citation_problems": r.citation_problems,
        "error": r.error,
    }
    return {"verdict": verdict, "note": f"finalized: {r.outcome}, citations {r.citation_state}"}


def _result(state: AgentState, deps: GraphDeps, termination: str, error: str) -> LangGraphResult:
    """The typed result, rebuilt from the JSON state (pure: the same state gives the same result)."""
    delivered = [source_from_json(s) for s in state["delivered"]]
    pack = ContextPack(
        sources=delivered, budget=deps.agent.context_budget, estimated_tokens=sum(s.estimated_tokens for s in delivered)
    )
    result = LangGraphResult(
        question=deps.question,
        scenario=deps.scenario.name,
        mode=deps.retrieval["mode"],
        reranked=deps.retrieval["reranker"] is not None,
        outcome="generation_failed",
        decided_by="error",
        context=pack,
        answer=RagAnswer.model_validate(state["answer"]) if state["answer"] else None,
        error=error,
        termination=termination,
        searches=[search_from_json(s) for s in state["searches"]],
        llm_calls=state["llm_calls"],
        tool_calls=state["tool_calls"],
        undelivered=[source_from_json(s) for s in state["pending"]],
        config={k: deps.retrieval[k] for k in ("mode", "top_k", "candidates", "rrf_k")} | deps.agent.__dict__,
        generation=GenerationInfo(
            mode=deps.generation,
            model=deps.model,
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            latency_ms=state["latency_ms"],
            stop_reason=state["stop_reason"],
        ),
    )
    return finalize(
        result,
        deps.scenario,
        deps.settings,
        [hit_from_json(h) for h in state["hits"]],
        state["retrieval_ms"],
        deps.started,
    )


# ----------------------------------------------------------------------------------------------- graph


def _after(target: str):
    def route(state: AgentState) -> str:
        return "finalize" if state["termination"] else target

    route.__name__ = f"finalize_or_{target}"
    return route


def graph_builder(state_schema: type = AgentState) -> StateGraph:
    """The agent's nodes and edges up to ``finalize``; ``build_graph`` ends there, the conversation graph
    (``rag/conversation.py``) continues with human review and publication."""
    g = StateGraph(state_schema, context_schema=GraphDeps)
    g.add_node("check_limits", check_limits)
    g.add_node("call_model", call_model)
    g.add_node("nudge", nudge)
    g.add_node("reject_mixed_turn", reject_mixed_turn)
    g.add_node("accept_answer", accept_answer)
    g.add_node("run_searches", run_searches)
    g.add_node("finalize", finish)
    g.add_edge(START, "check_limits")
    g.add_conditional_edges("check_limits", _after("call_model"), ["call_model", "finalize"])
    g.add_conditional_edges(
        "call_model", route_tool_calls, ["finalize", "nudge", "reject_mixed_turn", "accept_answer", "run_searches"]
    )
    for node in ("nudge", "reject_mixed_turn", "accept_answer", "run_searches"):
        g.add_conditional_edges(node, _after("check_limits"), ["check_limits", "finalize"])
    return g


def build_graph():
    """The stateless graph: no checkpointer, one question per invocation."""
    g = graph_builder()
    g.add_edge("finalize", END)
    return g.compile()


GRAPH = build_graph()


def graph_mermaid(graph: Any = None) -> str:
    """Mermaid source of a compiled graph (default: the stateless one), generated locally (no rendering service)."""
    return (graph or GRAPH).get_graph().draw_mermaid()


def graph_dot(executed: set[str] = frozenset(), graph: Any = None) -> str:
    """Graphviz DOT of a compiled graph (default: the stateless one), rendered by Streamlit in the browser; executed
    nodes highlighted."""
    g = (graph or GRAPH).get_graph()
    lines = ["digraph G {", "  rankdir=TB; node [shape=box, style=rounded, fontsize=10];"]
    for node_id in g.nodes:
        style = ', style="rounded,filled", fillcolor="#cde4ff"' if node_id in executed else ""
        lines.append(f'  "{node_id}" [label="{node_id.strip("_")}"{style}];')
    for e in g.edges:
        lines.append(f'  "{e.source}" -> "{e.target}"{" [style=dashed]" if e.conditional else ""};')
    return "\n".join(lines + ["}"])


def turn_state(task: str) -> dict[str, Any]:
    """Everything that belongs to one question: its messages, trajectory, evidence, counters and verdict."""
    return {
        "messages": [HumanMessage(task)],
        "searches": [],
        "delivered": [],
        "pending": [],
        "seen": {},
        "hits": [],
        "answer": None,
        "llm_calls": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_ms": 0.0,
        "retrieval_ms": 0.0,
        "stop_reason": None,
        "nudged": False,
        "termination": "",
        "error": "",
        "note": "",
        "verdict": None,
    }


def make_deps(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    question: str,
    *,
    mode: str,
    reranker: Reranker | None,
    top_k: int,
    candidates: int,
    rrf_k: int,
    agent: AgentConfig,
    generation: Generation,
    settings: Settings,
    model_client: ModelClient | None,
    chunking: ChunkingConfig,
    collection: str,
    retrieval_backend: RetrievalBackend | None,
    started: float,
) -> GraphDeps:
    """The runtime context of one invocation: services are built here and never enter the (checkpointed) state. A
    thinking mode the agentic pipelines cannot resend is refused here, before any model call (``thinking_error``)."""
    if error := thinking_error(settings):
        raise ValueError(error)
    if model_client is None and generation == "mock":
        model_client = AgenticMockClient()
    model = chat_model(settings, transport=model_client)
    doc_types = sorted({d.doc_type for d in scenario.documents if d.doc_type})
    if retrieval_backend is None:
        search = local_search(
            client, embedder, scenario, mode, top_k, candidates, reranker, rrf_k, chunking, collection
        )
    else:
        search = retrieval_backend.search
    return GraphDeps(
        question,
        scenario,
        doc_types,
        agent,
        dict(mode=mode, top_k=top_k, candidates=candidates, rrf_k=rrf_k, reranker=reranker),
        search,
        agent_chain(model),
        settings,
        generation,
        model_client.model if model_client else settings.model,
        started,
        retrieval_backend,
    )


def backend_config_error(
    backend: RetrievalBackend,
    *,
    mode: str,
    top_k: int,
    candidates: int,
    rrf_k: int,
    reranker: Any,
    chunking: ChunkingConfig,
    collection: str,
) -> str:
    """'' when ``backend`` serves exactly the retrieval configuration this run reports; otherwise why not. Checked
    before any model call, so a backend set up for top-k 1 can never answer a run that advertises top-k 5."""
    served = getattr(backend, "expected", None)
    if served is None:
        return (
            "retrieval preflight failed: retrieval backend configuration differs: the backend does not "
            "declare the configuration it serves"
        )
    wanted = {
        "mode": mode,
        "top_k": top_k,
        "candidates": candidates,
        "rrf_k": rrf_k,
        "reranker": getattr(reranker, "model_name", reranker),
    }
    diffs = [
        f"{k} {getattr(served, k)!r} (backend) vs {v!r} (this run)"
        for k, v in wanted.items()
        if getattr(served, k) != v
    ]
    if chunking != ChunkingConfig():
        diffs.append("custom chunking is not supported by the retrieval backend")
    if collection != COLLECTION:
        diffs.append(f"collection {collection!r} is not supported by the retrieval backend (it uses {COLLECTION!r})")
    return f"retrieval preflight failed: retrieval backend configuration differs: {'; '.join(diffs)}" if diffs else ""


def stream_graph(
    graph: Any,
    graph_input: Any,
    config: dict[str, Any],
    deps: GraphDeps,
    events: list[dict[str, Any]],
    state: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Run ``graph`` and log one event per node update; returns the last state values and a recursion-limit
    error ('' if none). A pause for human review is logged as ``__interrupt__``."""
    with tracing_context(enabled=False):
        try:
            for mode_, chunk in graph.stream(graph_input, config, context=deps, stream_mode=["updates", "values"]):
                if mode_ == "values":
                    state = chunk
                else:
                    for node, update in chunk.items():
                        detail = (
                            update.get("note", "")
                            if isinstance(update, dict)
                            else "paused: waiting for a human decision"
                        )
                        events.append({"step": len(events) + 1, "node": node, "detail": detail})
        except GraphRecursionError:
            error = f"generation failed: graph recursion limit {config['recursion_limit']} reached"
            events.append({"step": len(events) + 1, "node": "recursion_limit", "detail": error})
            return state, error
    return state, ""


def recursion_backstop(agent: AgentConfig) -> int:
    return 4 * agent.max_llm_calls + 10  # backstop only; AgentConfig limits decide


def _langgraph_attributes(result: LangGraphResult, *args: Any, **kwargs: Any) -> dict[str, Any]:
    gen = result.generation
    return {
        "ledgerwizard__outcome": result.outcome,
        "ledgerwizard__termination": result.termination,
        "ledgerwizard__citation_state": result.citation_state,
        "ledgerwizard__model_calls": result.llm_calls,
        "ledgerwizard__searches": len(result.searches),
        "ledgerwizard__retrieval__transport": result.retrieval_backend,
        "gen_ai__request__model": gen.model if gen else None,
        "gen_ai__usage__input_tokens": gen.input_tokens if gen else None,
        "gen_ai__usage__output_tokens": gen.output_tokens if gen else None,
        "ledgerwizard__est_cost_usd": gen.est_cost_usd if gen else None,
        "error_type": result.termination if result.termination not in ("submitted", "") else None,
    }


@telemetry.instrument(
    "invoke_agent langgraph_rag",
    start=lambda *a, **k: {
        "gen_ai__operation__name": "invoke_agent",
        "gen_ai__agent__name": "langgraph_rag",
        "ledgerwizard__pipeline": "langgraph",
        "ledgerwizard__generation": k.get("generation", "mock"),
        "ledgerwizard__retrieval__top_k": k.get("top_k", 5),
    },
    end=_langgraph_attributes,
)
def ask_langgraph(
    client: QdrantClient,
    embedder: Embedder,
    scenario: Scenario,
    question: str,
    *,
    mode: str = "hybrid",
    reranker: Reranker | None = None,
    top_k: int = 5,
    candidates: int = 20,
    rrf_k: int = 60,
    agent: AgentConfig = AgentConfig(),
    generation: Generation = "mock",
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    chunking: ChunkingConfig = ChunkingConfig(),
    collection: str = COLLECTION,
    recursion_limit: int | None = None,
    retrieval_backend: RetrievalBackend | None = None,
) -> LangGraphResult:
    """Answer one question with the LangGraph pipeline (stateless: no checkpointer, no memory). ``generation="mock"``
    routes ChatAnthropic's transport to ``AgenticMockClient`` (offline); ``model_client`` replaces the transport
    (replay, recording); ``"live"`` without one uses ChatAnthropic's own Anthropic client (RAG timeout,
    ``RAG_MAX_RETRIES``).

    ``retrieval_backend`` replaces in-process retrieval (the default) with another implementation of the retrieval
    boundary, such as ``mcp_retrieval.client.McpRetrieval``. Its preflight runs before the first model call; a
    failure is never silently replaced by local retrieval."""
    started = time.perf_counter()
    settings = settings or Settings.from_env()
    deps = make_deps(
        client,
        embedder,
        scenario,
        question,
        mode=mode,
        reranker=reranker,
        top_k=top_k,
        candidates=candidates,
        rrf_k=rrf_k,
        agent=agent,
        generation=generation,
        settings=settings,
        model_client=model_client,
        chunking=chunking,
        collection=collection,
        retrieval_backend=retrieval_backend,
        started=started,
    )
    state = turn_state(task_message(question, deps.doc_types))
    events = deps.events
    if retrieval_backend is not None:  # the backend must serve exactly this run's configuration, and be ready
        error = (
            backend_config_error(
                retrieval_backend,
                mode=mode,
                top_k=top_k,
                candidates=candidates,
                rrf_k=rrf_k,
                reranker=reranker,
                chunking=chunking,
                collection=collection,
            )
            or retrieval_backend.preflight()
        )
    else:
        error = preflight_error(client, embedder, scenario, mode, top_k, candidates, rrf_k, chunking, collection)
    if error:
        return _with_backend(_result(state, deps, "retrieval_failed", error), retrieval_backend)  # no model call
    limit = recursion_limit or recursion_backstop(agent)
    state, error = stream_graph(GRAPH, state, {"recursion_limit": limit}, deps, events, state)
    if error:
        state = state | {"termination": "recursion_limit", "error": error}
    result = _result(state, deps, state["termination"], state["error"])
    result.events = events
    return _with_backend(result, retrieval_backend)


def _with_backend(result: LangGraphResult, backend: RetrievalBackend | None) -> LangGraphResult:
    if backend is not None:
        result.retrieval_backend, result.backend_calls = backend.name, list(backend.calls)
    return result
