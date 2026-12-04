"""``ledger-wizard-mcp``: run the retrieval MCP server, or demonstrate a client against it. No LLM API calls.

    ledger-wizard-mcp serve --scenario a_normal [--index memory|qdrant] [...]    the stdio server (for any MCP host)
    ledger-wizard-mcp demo  --scenario a_normal --query "NW-118" [--doc-type T]  discovery, resources, tool calls
    ledger-wizard-mcp ask   --scenario a_normal --question "..." [--top-k 1]     mock LangGraph run, retrieval via MCP

``demo`` and ``ask`` launch the server themselves as a stdio subprocess and close it when they finish.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import anyio
from mcp import Client

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.rag.dispatch import answer
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings

from . import server
from .client import DEFAULT_TIMEOUT_S, McpRetrieval, _text, expected_config, server_parameters
from .contract import READINESS_URI, SCENARIO_URI, TOOL_NAME, SearchResult


async def demo(target: Any, query: str, doc_type: str | None, out: Any = print) -> int:
    """Walk through the protocol with the SDK's Client: negotiation, discovery, resources, structured calls."""
    async with Client(target, read_timeout_seconds=DEFAULT_TIMEOUT_S) as c:
        caps = c.server_capabilities
        out(
            f"connected: protocol {c.protocol_version}, server {getattr(c.server_info, 'name', None)!r}, "
            f"capabilities tools={caps.tools is not None} resources={caps.resources is not None} "
            f"prompts={caps.prompts is not None}"
        )
        for t in (await c.list_tools()).tools:
            read_only = t.annotations.read_only_hint if t.annotations else None
            out(
                f"tool {t.name!r} (read-only hint: {read_only}); input {json.dumps(t.input_schema['properties'])}; "
                f"required {t.input_schema.get('required')}; output fields {sorted((t.output_schema or {}).get('properties', {}))}"
            )
        for r in (await c.list_resources()).resources:
            out(f"resource {r.uri} ({r.mime_type}): {r.description}")
        for uri in (SCENARIO_URI, READINESS_URI):
            out(f"read {uri}: {_text((await c.read_resource(uri)).contents)}")
        res = await c.call_tool(TOOL_NAME, {"query": query, "doc_type": doc_type})
        if res.is_error:
            out(f"tool error: {_text(res.content)}")
            return 1
        result = SearchResult.model_validate(res.structured_content)
        out(f"search {query!r} (filter {doc_type}): {len(result.hits)} hit(s), notes {result.notes}")
        for h in result.hits:
            out(
                f"  #{h.rank} {h.chunk.doc_id} ({h.chunk.doc_type}) chars {h.chunk.char_start}-{h.chunk.char_end} "
                f"score {h.score:.4f} chunk {h.chunk.chunk_id}"
            )
        bad = await c.call_tool(TOOL_NAME, {"query": query, "doc_type": "no_such_type"})
        out(f"tool-level error example: is_error={bad.is_error}: {_text(bad.content)}")
    out("disconnected: the server process has been closed")
    return 0


def ask(args: argparse.Namespace, out: Any = print) -> int:
    """A complete mock-mode LangGraph run whose retrieval goes through the MCP server (no API call)."""
    scenario = load_scenario(args.scenario)
    config = _config(args)
    with McpRetrieval(server_parameters(args.scenario, config), scenario, config) as backend:
        # the run reports exactly the configuration the server is launched with and checked against
        settings = RetrievalSettings(config.mode, config.top_k, config.candidates, config.rrf_k)
        retrieval = Retrieval(None, None, config.reranker, settings)  # type: ignore[arg-type]  # served by MCP
        r = answer(
            "langgraph", retrieval, scenario, args.question, settings=Settings.from_env(), retrieval_backend=backend
        )
        out(f"backend {r.retrieval_backend}: {backend.connection}")
    for call in r.backend_calls:
        out(
            f"  MCP {call['tool']}({call['query']!r}, doc_type={call['doc_type']}) -> {call['status']}, "
            f"{len(call.get('hits', []))} hit(s), {call['ms']} ms"
        )
    for s in r.searches:
        out(f"  search #{s.number} [{s.status}] {s.query!r}: new {s.delivered}, already {s.already_provided}")
    out(
        f"outcome {r.outcome} ({r.termination}); evidence {[s.doc_id for s in r.context.sources]}; "
        f"citations verified: {r.verified}; model calls {r.llm_calls} (offline stand-in)"
    )
    out(f"answer: {r.answer.answer if r.answer else r.error}")
    return 0 if r.termination == "submitted" else 1


def _config(args: argparse.Namespace) -> Any:
    return expected_config(
        mode=args.mode, top_k=args.top_k, candidates=args.candidates, rerank=not args.no_rerank, index=args.index
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["serve"]:
        server.main(argv[1:])
        return 0
    p = argparse.ArgumentParser(prog="ledger-wizard-mcp", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("serve", help="run the stdio server (options: ledger-wizard-mcp serve --help)")
    for name in ("demo", "ask"):
        q = sub.add_parser(name)
        q.add_argument("--scenario", required=True)
        q.add_argument("--mode", default="hybrid")
        q.add_argument("--top-k", type=int, default=5)
        q.add_argument("--candidates", type=int, default=20)
        q.add_argument("--no-rerank", action="store_true")
        q.add_argument("--index", choices=["memory", "qdrant"], default="memory")
        q.add_argument("--query" if name == "demo" else "--question", required=True)
        if name == "demo":
            q.add_argument("--doc-type", default=None)
    args = p.parse_args(argv)
    if args.command == "ask":
        return ask(args)
    return anyio.run(demo, server_parameters(args.scenario, _config(args)), args.query, args.doc_type)
