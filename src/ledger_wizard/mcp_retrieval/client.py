"""MCP client side: launch the retrieval server over stdio and use it as the agent's retrieval backend.

``McpRetrieval`` implements the retrieval boundary (``search(query, doc_type) -> RetrievalResult`` and
``preflight()``) for ``ask_langgraph``. It owns one connection for a whole question run. The SDK ``Client`` is
async and the LangGraph nodes are synchronous, so the connection lives in an anyio *blocking portal*: one event loop
on a helper thread for the duration of the ``with`` block, closed with it (no persistent worker).

Every structured result is validated before it can become evidence: the shared ``SearchResult`` schema, the
configured scenario and filter, chunk identity, and that each chunk's text equals the original document text at its
offsets (the host has the scenario's documents). Anything else is rejected as an MCP infrastructure failure, which
ends the run as ``retrieval_failed``; there is no fallback to local retrieval.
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

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.lexical import NoSearchableTermsError
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit, chunk_id

from .contract import READINESS_URI, SCENARIO_URI, TOOL_NAME, Readiness, ScenarioInfo, SearchResult
from .server import NO_TERMS

DEFAULT_TIMEOUT_S = 60.0


class McpContractError(RuntimeError):
    """The server's answer does not fit the contract or the configured scenario."""


def server_parameters(scenario: str, *, mode: str = "hybrid", top_k: int = 5, candidates: int = 20, rrf_k: int = 60,
                      rerank: bool = True, index: str = "memory", qdrant_url: str | None = None) -> StdioServerParameters:
    """The trusted launch command: this interpreter, a fixed module and argument list, no shell. The child gets the
    SDK's minimal environment plus only what retrieval needs (never an API key)."""
    args = ["-m", "ledger_wizard.mcp_retrieval", "serve", "--scenario", scenario, "--mode", mode, "--top-k",
            str(top_k), "--candidates", str(candidates), "--rrf-k", str(rrf_k), "--index", index]
    args += [] if rerank else ["--no-rerank"]
    args += ["--qdrant-url", qdrant_url] if qdrant_url else []
    env = {"PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}
    if os.environ.get("LEDGERWIZARD_MODEL_CACHE"):
        env["LEDGERWIZARD_MODEL_CACHE"] = os.environ["LEDGERWIZARD_MODEL_CACHE"]
    return StdioServerParameters(command=sys.executable, args=args, env=env)


def _text(contents: list[Any]) -> str:
    return "".join(c.text for c in contents if isinstance(c, (TextContent, TextResourceContents)))


class McpRetrieval:
    """The retrieval boundary over MCP, for one question run: ``with McpRetrieval(target, scenario) as backend:``.

    ``target`` is ``server_parameters(...)`` (a stdio subprocess) or, in tests, an ``MCPServer`` (in memory)."""

    name = "mcp (stdio)"

    def __init__(self, target: Any, scenario: Scenario, timeout_s: float = DEFAULT_TIMEOUT_S):
        self.target, self.scenario, self.timeout_s = target, scenario, timeout_s
        self.calls: list[dict[str, Any]] = []
        self.connection: dict[str, Any] = {}
        self.error = ""
        self.info: ScenarioInfo | None = None
        self._docs = {d.doc_id: d for d in scenario.documents}

    def __enter__(self) -> McpRetrieval:
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        try:
            self._client_cm = self._portal.wrap_async_context_manager(
                Client(self.target, read_timeout_seconds=self.timeout_s))
            self.client = self._client_cm.__enter__()  # spawns the server and negotiates the protocol
            self.connection = {"protocol_version": self.client.protocol_version,
                               "server": getattr(self.client.server_info, "name", None)}
        except Exception as exc:  # reported by preflight(): no model call follows
            self._client_cm = None
            self.error = f"could not connect: {type(exc).__name__}: {exc}"
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            if self._client_cm is not None:
                self._client_cm.__exit__(*exc)  # closes the session; the SDK ends the subprocess
        finally:
            self._portal_cm.__exit__(None, None, None)

    def _call(self, fn: Any, *args: Any) -> Any:
        return self._portal.call(fn, *args)

    def _resource(self, uri: str, model: type[BaseModel]) -> Any:
        return model.model_validate_json(_text(self._call(self.client.read_resource, uri).contents))

    def preflight(self) -> str:
        """'' when the server is usable; otherwise why not. Checks the tool contract, the scenario identity and
        the server's own readiness (index present, compatible, fresh). Runs no query."""
        if self.error:
            return f"retrieval preflight failed (MCP): {self.error}"
        try:
            tools = {t.name: t for t in self._call(self.client.list_tools).tools}
            tool = tools.get(TOOL_NAME)
            if tool is None:
                raise McpContractError(f"the server has no {TOOL_NAME!r} tool")
            if set(tool.input_schema.get("properties", {})) != {"query", "doc_type"} or tool.input_schema.get(
                    "required") != ["query"]:
                raise McpContractError("unexpected input schema for search_documents")
            if set((tool.output_schema or {}).get("properties", {})) != set(SearchResult.model_fields):
                raise McpContractError("unexpected output schema for search_documents")
            self.info = self._resource(SCENARIO_URI, ScenarioInfo)
            if self.info.scenario != self.scenario.name:
                raise McpContractError(f"server is bound to {self.info.scenario!r}, not {self.scenario.name!r}")
            ready = self._resource(READINESS_URI, Readiness)
        except Exception as exc:
            return f"retrieval preflight failed (MCP): {type(exc).__name__}: {exc}"
        return "" if ready.ready else f"retrieval preflight failed (MCP): {ready.detail}"

    def search(self, query: str, doc_type: str | None) -> RetrievalResult:
        """One ``search_documents`` tool call, validated and converted to the local retrieval result."""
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
            if NO_TERMS in message:  # a property of the query, not an infrastructure failure
                raise NoSearchableTermsError(message)
            raise RuntimeError(f"MCP tool error: {message}")
        try:
            result = self._validate(res.structured_content, query, doc_type)
        except (ValidationError, McpContractError) as exc:
            entry["status"] = "rejected"
            raise McpContractError(f"invalid MCP search result: {exc}") from exc
        entry |= {"status": "ok", "hits": [h.chunk.chunk_id for h in result.hits]}
        return RetrievalResult(
            result.config.mode, result.reranked,  # type: ignore[arg-type]
            [RankedHit(SearchHit(h.chunk.retriever_score, h.chunk.scenario_id, h.chunk.doc_id, h.chunk.doc_type,
                                 h.chunk.chunk_index, h.chunk.char_start, h.chunk.char_end, h.chunk.text,
                                 h.chunk.token_count),
                       h.rank, h.score, h.dense_rank, h.dense_score, h.bm25_rank, h.bm25_score, h.rrf_score,
                       h.rerank_score) for h in result.hits],
            result.candidates, result.timings_ms, result.notes)

    def _validate(self, structured: Any, query: str, doc_type: str | None) -> SearchResult:
        if structured is None:
            raise McpContractError("no structured result")
        r = SearchResult.model_validate(structured)
        if (r.scenario, r.query, r.doc_type) != (self.scenario.name, query, doc_type):
            raise McpContractError("result is for another scenario, query or filter")
        if self.info is not None and r.config != self.info.config:
            raise McpContractError("result reports a different retrieval configuration")
        if [h.rank for h in r.hits] != list(range(1, len(r.hits) + 1)) or len(r.hits) > r.config.top_k:
            raise McpContractError("ranks are not 1..n within top-k")
        for h in r.hits:
            c, doc = h.chunk, self._docs.get(h.chunk.doc_id)
            if c.scenario_id != self.scenario.name or doc is None:
                raise McpContractError(f"chunk {c.chunk_id} is outside the configured scenario")
            if (doc_type is not None and c.doc_type != doc_type) or c.doc_type != doc.doc_type:
                raise McpContractError(f"chunk {c.chunk_id} does not match the document type")
            if c.chunk_id != chunk_id(c.scenario_id, c.doc_id, c.chunk_index):
                raise McpContractError(f"chunk {c.chunk_id} has an inconsistent identity")
            if not 0 <= c.char_start < c.char_end <= len(doc.text) or doc.text[c.char_start:c.char_end] != c.text:
                raise McpContractError(f"chunk {c.chunk_id} text does not match the document at its offsets")
        return r
