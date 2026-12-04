"""CLI: index scenarios into Qdrant, search them (dense / BM25 / hybrid, optional reranking), evaluate.

    ledger-wizard-retrieval index [SCENARIO ...]
    ledger-wizard-retrieval search SCENARIO "query" [--mode dense|bm25|hybrid] [--rerank]
                                   [--top-k 5] [--candidates 20] [--rrf-k 60] [--doc-type TYPE]
    ledger-wizard-retrieval eval [--top-k 5] [--candidates 20] [--repeats 3] [--server] [--json PATH]

QDRANT_URL (default http://127.0.0.1:6333) and LEDGERWIZARD_MODEL_CACHE configure the server and
the model cache. ``eval`` indexes into an in-memory Qdrant by default (reproducible, never touches the
server's collections); ``--server`` uses the running server instead. Uses the real models; tests
inject fakes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.retrieval.embedding import BgeEmbedder, Embedder
from ledger_wizard.retrieval.evaluation import DATASET, evaluate, format_report, load_queries
from ledger_wizard.retrieval.rerank import CrossEncoderReranker, Reranker
from ledger_wizard.retrieval.search import DEFAULT_CANDIDATES, DEFAULT_RRF_K, MODES, retrieve
from ledger_wizard.retrieval.store import COLLECTION, index_scenario

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"


def connect() -> QdrantClient:
    return QdrantClient(url=os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL), timeout=30)


def connect_memory() -> QdrantClient:
    return QdrantClient(":memory:")


def load_embedder() -> Embedder:
    return BgeEmbedder()


def load_reranker() -> Reranker:
    return CrossEncoderReranker()


def _timed(load):
    started = time.perf_counter()
    value = load()
    return value, time.perf_counter() - started


def _search(args: argparse.Namespace) -> int:
    client, embedder = connect(), load_embedder()
    reranker = load_reranker() if args.rerank else None
    result = retrieve(
        client,
        embedder,
        load_scenario(args.scenario),
        args.query,
        args.mode,
        args.top_k,
        args.candidates,
        args.doc_type,
        reranker,
        args.rrf_k,
    )
    t = result.timings_ms
    print(
        f"{args.mode}{' + rerank' if args.rerank else ''}: {len(result.hits)} hit(s) from {result.candidates} "
        f"candidate(s) | retrieval {t['retrieval']:.0f} ms, rerank {t.get('rerank', 0):.0f} ms, "
        f"total {t['total']:.0f} ms"
    )
    for note in result.notes:
        print(f"note: {note}")
    for h in result.hits:
        parts = [
            f"dense #{h.dense_rank} {h.dense_score:.4f}" if h.dense_rank else "",
            f"bm25 #{h.bm25_rank} {h.bm25_score:.3f}" if h.bm25_rank else "",
            f"rrf {h.rrf_score:.4f}" if h.rrf_score is not None else "",
            f"rerank {h.rerank_score:.3f}" if h.rerank_score is not None else "",
        ]
        snippet = " ".join(h.hit.text.split())[:80]
        print(
            f"{h.rank}. {h.hit.doc_id} [{h.hit.doc_type}] chunk {h.hit.chunk_index} "
            f"chars {h.hit.char_start}-{h.hit.char_end} | {' | '.join(p for p in parts if p)} | {snippet}"
        )
    return 0


def _eval(args: argparse.Namespace) -> int:
    queries = load_queries(args.dataset)
    scenarios = {name: load_scenario(name) for name in sorted({q.scenario for q in queries})}
    client = connect() if args.server else connect_memory()
    embedder, embed_s = _timed(load_embedder)
    reranker, rerank_s = _timed(load_reranker)
    started = time.perf_counter()
    for scenario in scenarios.values():
        index_scenario(client, embedder, scenario, payload_index=args.server)
    index_s = time.perf_counter() - started
    print(
        f"Qdrant: {'server ' + os.environ.get('QDRANT_URL', DEFAULT_QDRANT_URL) if args.server else 'in-memory'}"
        f" | {len(queries)} queries over {len(scenarios)} scenarios"
    )
    print(f"Cold start: embedding model load {embed_s:.2f} s, reranker load {rerank_s:.2f} s, indexing {index_s:.2f} s")
    reports = evaluate(
        client, embedder, reranker, queries, scenarios, args.top_k, args.candidates, args.rrf_k, args.repeats
    )
    print(format_report(reports, args.top_k, args.candidates))
    if args.json:
        payload = {
            "cold_start_s": {
                "embedding_model": round(embed_s, 3),
                "reranker": round(rerank_s, 3),
                "indexing": round(index_s, 3),
            },
            "settings": {
                "top_k": args.top_k,
                "candidates": args.candidates,
                "rrf_k": args.rrf_k,
                "repeats": args.repeats,
                "qdrant": "server" if args.server else "memory",
            },
            "configs": [asdict(r) for r in reports],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-retrieval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="(re)index scenarios; default: all")
    p_index.add_argument("scenarios", nargs="*")
    p_search = sub.add_parser("search", help="search within one scenario")
    p_search.add_argument("scenario")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=MODES, default="dense")
    p_search.add_argument("--rerank", action="store_true")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    p_search.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    p_search.add_argument("--doc-type")
    p_eval = sub.add_parser("eval", help="compare the six retrieval configurations on the evaluation dataset")
    p_eval.add_argument("--dataset", type=Path, default=DATASET)
    p_eval.add_argument("--top-k", type=int, default=5)
    p_eval.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    p_eval.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    p_eval.add_argument("--repeats", type=int, default=3)
    p_eval.add_argument("--server", action="store_true", help="use the Qdrant server instead of in-memory Qdrant")
    p_eval.add_argument("--json", help="also write the raw results to this file")
    args = parser.parse_args(argv)

    if args.command == "search":
        return _search(args)
    if args.command == "eval":
        return _eval(args)
    client, embedder = connect(), load_embedder()
    print(f"model {embedder.model_name} ({embedder.dim} dims), collection {COLLECTION}")
    for name in args.scenarios or list_scenarios():
        r = index_scenario(client, embedder, load_scenario(name))
        skipped = f", skipped empty: {r.skipped_empty}" if r.skipped_empty else ""
        print(
            f"{r.scenario_id}: {r.documents} docs, {r.chunks} chunks, points {r.points_before} -> "
            f"{r.points_after}, {r.seconds:.2f}s{skipped}"
        )
    return 0
