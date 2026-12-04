"""``ledger-wizard-observe``: a local OpenTelemetry demonstration and span inspection (offline, no API call).

    uv run ledger-wizard-observe demo [--out DIR]     run representative offline flows with local tracing
    uv run ledger-wizard-observe show FILE            print the span trees of a saved spans file

``demo`` runs, each in its own trace: the accounting agent (scripted mock), Standard RAG, native Agentic RAG and
LangGraph Agentic RAG (offline stand-in models over an in-memory Qdrant index built with the cached embedding and
reranker models), the LangGraph question again with retrieval behind the stdio MCP server, and one stateful
conversation turn that pauses for review followed by the review decision (a separate
trace linked to the turn). Spans go to a local JSON-lines file (``~/.ledgerwizard/telemetry`` by default); nothing
is sent anywhere. Telemetry carries no prompts, document text or model output.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ledger_wizard import telemetry

QUESTION = "What is the total of invoice SI-0042?"


def default_dir() -> Path:
    """``LEDGERWIZARD_TELEMETRY_DIR`` or ``~/.ledgerwizard/telemetry`` (outside Git)."""
    return Path(os.environ.get("LEDGERWIZARD_TELEMETRY_DIR") or Path.home() / ".ledgerwizard" / "telemetry")


def span_rows(spans: list[dict[str, Any]], trace_id: str) -> list[dict[str, Any]]:
    """The spans of one trace in execution order, with depth and start offset (for tables and checks)."""
    members = [s for s in spans if s["trace_id"] == trace_id]
    if not members:
        return []
    ids = {s["span_id"] for s in members}
    start = min(s["start_ns"] for s in members)
    rows: list[dict[str, Any]] = []

    def walk(parent: str | None, depth: int) -> None:
        for s in sorted(
            (x for x in members if x["parent_id"] == parent or (parent is None and x["parent_id"] not in ids)),
            key=lambda x: x["start_ns"],
        ):
            rows.append(
                {
                    "depth": depth,
                    "name": s["name"],
                    "start_ms": round((s["start_ns"] - start) / 1e6, 3),
                    "duration_ms": s["duration_ms"],
                    "status": s["status"],
                    "error_type": s["attributes"].get("error.type"),
                    "attributes": s["attributes"],
                    "links": len(s.get("links", [])),
                    "span_id": s["span_id"],
                }
            )
            walk(s["span_id"], depth + 1)

    walk(None, 0)
    return rows


def traces(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per trace: its root span name, start and duration, in time order."""
    roots = [s for s in spans if s["parent_id"] is None]
    return [
        {
            "trace_id": s["trace_id"],
            "name": s["name"],
            "start_ns": s["start_ns"],
            "duration_ms": s["duration_ms"],
            "spans": sum(x["trace_id"] == s["trace_id"] for x in spans),
            "status": s["status"],
        }
        for s in sorted(roots, key=lambda x: x["start_ns"])
    ]


def review_phases(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each review decision: the original turn's execution, the human waiting time and the review execution,
    kept apart (waiting time is never counted as inference or review time)."""
    out = []
    for s in spans:
        if s["name"] != "human_review decision":
            continue
        a = s["attributes"]
        linked = {lk["span_id"] for lk in s.get("links", [])}
        out.append(
            {
                "conversation": a.get("gen_ai.conversation.id"),
                "decision": a.get("ledgerwizard.review.decision"),
                "original_execution_ms": a.get("ledgerwizard.original.total_ms"),
                "original_generation_ms": a.get("ledgerwizard.original.generation_ms"),
                "human_waiting_ms": a.get("ledgerwizard.review.waiting_ms"),
                "review_execution_ms": s["duration_ms"],
                "linked_to_turn": bool(linked),
                "status": a.get("ledgerwizard.turn_status"),
            }
        )
    return out


def run_demo(out_dir: Path, client: Any, embedder: Any, reranker: Any = None, mcp: bool = False) -> dict[str, Any]:
    """Run the representative flows with local tracing into ``out_dir`` and return a summary."""
    from ledger_wizard.config import Settings
    from ledger_wizard.ingestion import load_scenario
    from ledger_wizard.rag import conversation as cv
    from ledger_wizard.rag.agentic import ask_agentic
    from ledger_wizard.rag.langgraph_agentic import ask_langgraph
    from ledger_wizard.rag.pipeline import ask
    from ledger_wizard.retrieval.store import index_scenario
    from ledger_wizard.workflow import run_scenario

    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S")
    path = Path(out_dir) / f"{stamp}_demo_spans.jsonl"
    telemetry.configure(telemetry.JsonlSpanExporter(path))
    try:
        scenario, settings = load_scenario("a_normal"), Settings()
        index_scenario(client, embedder, scenario, payload_index=False)
        accounting = run_scenario("a_normal", Settings(mode="mock"))
        kw = dict(candidates=10, settings=settings, reranker=reranker)
        standard = ask(client, embedder, scenario, QUESTION, **kw)
        native = ask_agentic(client, embedder, scenario, QUESTION, **kw)
        graph = ask_langgraph(client, embedder, scenario, QUESTION, **kw)
        via_mcp = None
        if mcp:  # the same question with retrieval behind the stdio MCP server (host-side retrieval spans)
            from ledger_wizard.mcp_retrieval.client import McpRetrieval, expected_config, server_parameters

            config = expected_config(top_k=5, candidates=10, rerank=reranker is not None, index="memory")
            with McpRetrieval(server_parameters("a_normal", config), scenario, config) as backend:
                via_mcp = ask_langgraph(None, None, scenario, QUESTION, retrieval_backend=backend, **kw)
        db = Path(tempfile.mkdtemp()) / "conversations.sqlite"  # a throwaway database for the demo
        tid = cv.new_thread_id()
        with cv.open_store(db) as saver:
            paused = cv.ask_in_thread(
                saver,
                tid,
                client,
                embedder,
                scenario,
                QUESTION,
                cv.ThreadConfig(candidates=10, reranker=getattr(reranker, "model_name", None)),
                new=True,
                review=True,
                settings=settings,
                reranker=reranker,
            )
        with cv.open_store(db) as saver:
            decided = cv.decide_review(
                saver,
                tid,
                scenario,
                {"thread_id": tid, "turn": paused.turn, "review_id": paused.review["review_id"], "decision": "approve"},
                checkpoint_id=paused.checkpoint_id,
                settings=settings,
            )
    finally:
        telemetry.shutdown()
    spans = telemetry.load_spans(path)
    return {
        "spans_file": str(path),
        "spans": len(spans),
        "traces": traces(spans),
        "review_phases": review_phases(spans),
        "outcomes": {
            "accounting": accounting.ledger_status,
            "standard": standard.outcome,
            "agentic": native.outcome,
            "langgraph": graph.outcome,
            "langgraph_mcp": via_mcp.outcome if via_mcp else None,
            "turn": paused.status,
            "decision": decided.status,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-observe", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run offline flows with local tracing")
    demo.add_argument("--out", type=Path, default=None)
    demo.add_argument("--no-mcp", action="store_true", help="skip the question with retrieval over MCP")
    show = sub.add_parser("show", help="print the span trees of a saved spans file")
    show.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "demo":
        from ledger_wizard.retrieval.cli import connect_memory, load_embedder, load_reranker

        client = connect_memory()
        try:
            summary = run_demo(args.out or default_dir(), client, load_embedder(), load_reranker(), not args.no_mcp)
        finally:
            client.close()
        print(json.dumps({k: v for k, v in summary.items() if k != "traces"}, indent=1))
        for t in summary["traces"]:
            print(f"{t['name']}: {t['spans']} spans, {t['duration_ms']} ms, {t['status']}")
        return 0
    spans = telemetry.load_spans(args.file)
    for t in traces(spans):
        print(f"trace {t['trace_id'][:8]} {t['name']} ({t['duration_ms']} ms)")
        for r in span_rows(spans, t["trace_id"]):
            print(
                f"  {'  ' * r['depth']}{r['name']} [{r['duration_ms']} ms] {r['status']}"
                + (f" error={r['error_type']}" if r["error_type"] else "")
            )
    return 0
