"""MCP client side: launch the retrieval server over stdio and use it as the agent's retrieval backend.

``McpRetrieval`` implements the retrieval boundary (``search(query, doc_type) -> RetrievalResult`` and
``preflight()``) for ``ask_langgraph``. It owns one connection for a whole question run. The SDK ``Client`` is
async and the LangGraph nodes are synchronous, so the connection lives in an anyio *blocking portal*: one event loop
on a helper thread for the duration of the ``with`` block, closed with it (no persistent worker).

The host decides what it expects (``expected_config``: scenario, mode, top-k, candidates, RRF k, reranker, embedding
model, index) and launches the server from that same configuration (``server_parameters``). Before the first model
call, ``preflight`` checks the tool's input and output schema structure, the server's scenario and configuration
against the *host's* expectation (never the server's self-description), and the server's readiness. Every result is
then validated before it can become evidence: the shared ``SearchResult`` model (types, ranges, finite numbers), the
expected configuration, scenario and filter, ranks, unique chunks, reranking consistency, chunk identity, and that
each chunk's text equals the original document text at its offsets. Anything else is an MCP infrastructure failure:
the run ends as ``retrieval_failed``, with no fallback to local retrieval.

The host still trusts the launched server to perform the requested retrieval correctly: these checks catch malformed,
inconsistent or out-of-scope answers, not a server that returns other genuine chunks than a correct search would.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.types import TextContent, TextResourceContents
from pydantic import BaseModel, ValidationError

from ledger_wizard import telemetry
from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.embedding import MODEL_NAME
from ledger_wizard.retrieval.lexical import NoSearchableTermsError
from ledger_wizard.retrieval.rerank import RERANK_MODEL
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit, chunk_id

from .contract import (
    EXPECTED_INPUT_STRUCTURE,
    NO_SEARCHABLE_TERMS,
    READINESS_URI,
    SCENARIO_URI,
    TOOL_NAME,
    Readiness,
    RetrievalConfig,
    ScenarioInfo,
    SearchResult,
    schema_structure,
)

DEFAULT_TIMEOUT_S = 60.0
# How the SDK reports a ToolError to the client; only this exact text is the recoverable no-terms case.
NO_TERMS_TOOL_ERROR = f"Error executing tool {TOOL_NAME}: {NO_SEARCHABLE_TERMS}"


class McpContractError(RuntimeError):
    """The server's answer does not fit the contract or the host's expected configuration."""


def expected_config(
    *,
    mode: str = "hybrid",
    top_k: int = 5,
    candidates: int = 20,
    rrf_k: int = 60,
    rerank: bool = True,
    index: str = "memory",
) -> RetrievalConfig:
    """The configuration the host intends, from its own settings: the server must report exactly this."""
    return RetrievalConfig(
        mode=mode,
        top_k=top_k,
        candidates=candidates,
        rrf_k=rrf_k,  # type: ignore[arg-type]
        reranker=RERANK_MODEL if rerank else None,
        embedding=MODEL_NAME,
        index=index,
    )


def server_parameters(scenario: str, config: RetrievalConfig, qdrant_url: str | None = None) -> StdioServerParameters:
    """The trusted launch command for ``config``: this interpreter, a fixed module and argument list, no shell. The
    child gets the SDK's minimal environment plus only what retrieval needs (never an API key)."""
    args = [
        "-m",
        "ledger_wizard.mcp_retrieval",
        "serve",
        "--scenario",
        scenario,
        "--mode",
        config.mode,
        "--top-k",
        str(config.top_k),
        "--candidates",
        str(config.candidates),
        "--rrf-k",
        str(config.rrf_k),
        "--index",
        config.index,
    ]
    args += [] if config.reranker else ["--no-rerank"]
    args += ["--qdrant-url", qdrant_url] if qdrant_url else []
    env = {"PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    if os.environ.get("LEDGERWIZARD_MODEL_CACHE"):
        env["LEDGERWIZARD_MODEL_CACHE"] = os.environ["LEDGERWIZARD_MODEL_CACHE"]
    return StdioServerParameters(command=sys.executable, args=args, env=env)


def _text(contents: list[Any]) -> str:
    return "".join(c.text for c in contents if isinstance(c, (TextContent, TextResourceContents)))


def _differences(actual: RetrievalConfig, expected: RetrievalConfig) -> str:
    return "; ".join(
        f"{k}: server {getattr(actual, k)!r}, expected {v!r}"
        for k, v in expected.model_dump().items()
        if getattr(actual, k) != v
    )


class McpRetrieval:
    """The retrieval boundary over MCP, for one question run: ``with McpRetrieval(target, scenario, expected)``.

    ``target`` is ``server_parameters(...)`` (a stdio subprocess) or, in tests, an ``MCPServer`` (in memory)."""

    name = "mcp (stdio)"

    def __init__(
        self, target: Any, scenario: Scenario, expected: RetrievalConfig, timeout_s: float = DEFAULT_TIMEOUT_S
    ):
        self.target, self.scenario, self.expected, self.timeout_s = target, scenario, expected, timeout_s
        self.calls: list[dict[str, Any]] = []
        self.connection: dict[str, Any] = {}
        self.error = ""
        self.info: ScenarioInfo | None = None
        self._docs = {d.doc_id: d for d in scenario.documents}
        self._client_cm: Any = None

    def __enter__(self) -> McpRetrieval:
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        try:
            self._client_cm = self._portal.wrap_async_context_manager(
                Client(self.target, read_timeout_seconds=self.timeout_s)
            )
            self.client = self._client_cm.__enter__()  # spawns the server and negotiates the protocol
            self.connection = {
                "protocol_version": self.client.protocol_version,
                "server": getattr(self.client.server_info, "name", None),
            }
        except Exception as exc:  # reported by preflight(): no model call follows. The SDK has already ended a
            self._client_cm = None  # subprocess that started but failed discovery (tests check this).
            self.error = f"could not connect: {type(exc).__name__}: {exc}"
        except BaseException:  # interrupted: close the portal thread too, then let it propagate
            self._client_cm = None
            self._portal_cm.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        """Close the session and end the server process. A host exception raised inside the ``with`` block is not
        handed to the SDK's task group (which would wrap it in an ExceptionGroup): it propagates unchanged after the
        cleanup. If the cleanup itself fails, that failure is raised when there was no host exception, and otherwise
        attached to the host exception as a note, so neither is lost."""
        try:
            if self._client_cm is not None:
                self._client_cm.__exit__(None, None, None)  # closes the session; the SDK ends the subprocess
        except BaseException as cleanup:
            if exc is None:
                raise
            exc.add_note(f"MCP cleanup also failed: {type(cleanup).__name__}: {cleanup}")
        finally:
            self._portal_cm.__exit__(None, None, None)

    def _call(self, fn: Any, *args: Any) -> Any:
        return self._portal.call(fn, *args)

    def _resource(self, uri: str, model: type[BaseModel]) -> Any:
        return model.model_validate_json(_text(self._call(self.client.read_resource, uri).contents))

    def preflight(self) -> str:
        """'' when the server is the one the host intends and ready; otherwise why not. Runs no query."""
        if self.error:
            return f"retrieval preflight failed (MCP): {self.error}"
        try:
            tools = {t.name: t for t in self._call(self.client.list_tools).tools}
            tool = tools.get(TOOL_NAME)
            if tool is None:
                raise McpContractError(f"the server has no {TOOL_NAME!r} tool")
            if schema_structure(tool.input_schema) != EXPECTED_INPUT_STRUCTURE:
                raise McpContractError("incompatible input schema for search_documents")
            if schema_structure(tool.output_schema) != schema_structure(SearchResult.model_json_schema()):
                raise McpContractError("incompatible output schema for search_documents")
            self.info = self._resource(SCENARIO_URI, ScenarioInfo)
            if self.info.scenario != self.scenario.name:
                raise McpContractError(f"server is bound to {self.info.scenario!r}, not {self.scenario.name!r}")
            if self.info.doc_types != sorted({d.doc_type for d in self.scenario.documents if d.doc_type}):
                raise McpContractError("server reports other document types than the scenario has")
            if mismatch := _differences(self.info.config, self.expected):
                raise McpContractError(f"configuration mismatch: {mismatch}")
            ready = self._resource(READINESS_URI, Readiness)
            if ready.scenario != self.scenario.name:
                raise McpContractError(f"readiness is reported for {ready.scenario!r}, not {self.scenario.name!r}")
        except Exception as exc:
            return f"retrieval preflight failed (MCP): {type(exc).__name__}: {exc}"
        return "" if ready.ready else f"retrieval preflight failed (MCP): {ready.detail}"

    def search(self, query: str, doc_type: str | None) -> RetrievalResult:
        """One ``search_documents`` tool call, validated and converted to the local retrieval result. Traced as a
        host-side ``retrieval`` CLIENT span (the round trip seen by the host, not server-side work)."""
        with telemetry.retrieval_span("mcp (stdio)", ledgerwizard__mcp__tool=TOOL_NAME) as found:
            result = self._search(query, doc_type)
            telemetry.record_retrieval(found, result)
            return result

    def _search(self, query: str, doc_type: str | None) -> RetrievalResult:
        entry: dict[str, Any] = {"tool": TOOL_NAME, "query": query, "doc_type": doc_type}
        self.calls.append(entry)
        started = time.perf_counter()
        try:
            res = self._call(self.client.call_tool, TOOL_NAME, {"query": query, "doc_type": doc_type}, self.timeout_s)
        except Exception as exc:  # protocol error, timeout, disconnected server
            entry["status"] = "transport error"
            raise RuntimeError(f"MCP call failed: {type(exc).__name__}: {exc}") from exc
        finally:
            entry["ms"] = round(1000 * (time.perf_counter() - started), 1)
        if res.is_error:
            entry["status"] = "tool error"
            message = _text(res.content)
            if message == NO_TERMS_TOOL_ERROR:  # the one recoverable case: a property of the query
                raise NoSearchableTermsError(NO_SEARCHABLE_TERMS)
            raise RuntimeError(f"MCP tool error: {message}")
        try:
            result = self._validate(res.structured_content, query, doc_type)
        except (ValidationError, McpContractError) as exc:
            entry["status"] = "rejected"
            raise McpContractError(f"invalid MCP search result: {exc}") from exc
        entry |= {"status": "ok", "hits": [h.chunk.chunk_id for h in result.hits]}
        return RetrievalResult(
            result.config.mode,
            result.reranked,
            [
                RankedHit(
                    SearchHit(
                        h.chunk.retriever_score,
                        h.chunk.scenario_id,
                        h.chunk.doc_id,
                        h.chunk.doc_type,
                        h.chunk.chunk_index,
                        h.chunk.char_start,
                        h.chunk.char_end,
                        h.chunk.text,
                        h.chunk.token_count,
                    ),
                    h.rank,
                    h.score,
                    h.dense_rank,
                    h.dense_score,
                    h.bm25_rank,
                    h.bm25_score,
                    h.rrf_score,
                    h.rerank_score,
                )
                for h in result.hits
            ],
            result.candidates,
            result.timings_ms,
            result.notes,
        )

    def _validate(self, structured: Any, query: str, doc_type: str | None) -> SearchResult:
        if structured is None:
            raise McpContractError("no structured result")
        r = SearchResult.model_validate(structured)  # types, ranges and finite numbers (contract.py)
        if (r.scenario, r.query, r.doc_type) != (self.scenario.name, query, doc_type):
            raise McpContractError("result is for another scenario, query or filter")
        if r.config != self.expected:
            raise McpContractError(f"result reports another configuration: {_differences(r.config, self.expected)}")
        if r.reranked != (self.expected.reranker is not None):
            raise McpContractError("reported reranking does not match the configured reranker")
        if [h.rank for h in r.hits] != list(range(1, len(r.hits) + 1)) or len(r.hits) > r.config.top_k:
            raise McpContractError("ranks are not 1..n within top-k")
        if len({h.chunk.chunk_id for h in r.hits}) != len(r.hits):
            raise McpContractError("the same chunk is returned more than once")
        for h in r.hits:
            c, doc = h.chunk, self._docs.get(h.chunk.doc_id)
            if c.scenario_id != self.scenario.name or doc is None:
                raise McpContractError(f"chunk {c.chunk_id} is outside the configured scenario")
            if (doc_type is not None and c.doc_type != doc_type) or c.doc_type != doc.doc_type:
                raise McpContractError(f"chunk {c.chunk_id} does not match the document type")
            if c.chunk_id != chunk_id(c.scenario_id, c.doc_id, c.chunk_index):
                raise McpContractError(f"chunk {c.chunk_id} has an inconsistent identity")
            if not c.char_start < c.char_end <= len(doc.text) or doc.text[c.char_start : c.char_end] != c.text:
                raise McpContractError(f"chunk {c.chunk_id} text does not match the document at its offsets")
        return r
