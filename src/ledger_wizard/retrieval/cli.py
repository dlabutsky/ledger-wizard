"""CLI: index scenarios into Qdrant and run scenario-scoped semantic search.

    ledger-wizard-retrieval index [SCENARIO ...]
    ledger-wizard-retrieval search SCENARIO "query" [--top-k 5] [--doc-type TYPE]

QDRANT_URL (default http://127.0.0.1:6333) and LEDGERWIZARD_MODEL_CACHE configure the
server and the model cache. Uses the real model and server; tests inject fakes.
"""

from __future__ import annotations

import argparse
import os
import time

from qdrant_client import QdrantClient

from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.retrieval.embedding import BgeEmbedder, Embedder
from ledger_wizard.retrieval.store import COLLECTION, index_scenario, search_documents

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"


def connect() -> QdrantClient:
    return QdrantClient(url=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL), timeout=30)


def load_embedder() -> Embedder:
    return BgeEmbedder()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-retrieval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="(re)index scenarios; default: all")
    p_index.add_argument("scenarios", nargs="*")
    p_search = sub.add_parser("search", help="semantic search within one scenario")
    p_search.add_argument("scenario")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--doc-type")
    args = parser.parse_args(argv)

    client, embedder = connect(), load_embedder()
    print(f"model {embedder.model_name} ({embedder.dim} dims), collection {COLLECTION}")
    if args.command == "index":
        for name in args.scenarios or list_scenarios():
            r = index_scenario(client, embedder, load_scenario(name))
            skipped = f", skipped empty: {r.skipped_empty}" if r.skipped_empty else ""
            print(f"{r.scenario_id}: {r.documents} docs, {r.chunks} chunks, points {r.points_before} -> "
                  f"{r.points_after}, {r.seconds:.2f}s{skipped}")
        return 0
    started = time.perf_counter()
    hits = search_documents(client, embedder, load_scenario(args.scenario), args.query, args.top_k, args.doc_type)
    print(f"{len(hits)} hit(s) in {1000 * (time.perf_counter() - started):.0f} ms")
    for rank, h in enumerate(hits, 1):
        snippet = " ".join(h.text.split())[:100]
        print(f"{rank}. {h.score:.4f} {h.doc_id} [{h.doc_type}] chunk {h.chunk_index} "
              f"chars {h.char_start}-{h.char_end}: {snippet}")
    return 0
