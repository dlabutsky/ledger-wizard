"""Retrieval evaluation: six configurations (dense / BM25 / hybrid, each with and without reranking).

Relevance is judged per *document*: chunks are collapsed to their document in rank order.

* Recall@K = |relevant ∩ top-K documents| / |relevant|; MRR = mean of 1 / rank of the first relevant
  document (0 if none is returned). Only queries with at least one relevant document count.
* Queries without any relevant document are reported separately ("no_relevant"): how often a
  configuration still returns results and what its top score was. A ranking metric would be undefined.
* Metadata-filtered queries are checked for filter violations.
* Latency is warm (models loaded, one warm-up query per configuration discarded); the median of
  ``repeats`` runs per query, then the median and p95 across queries. Model loading (cold start) is
  measured by the caller.

The expected document IDs live in ``evaluation/retrieval_queries.json`` and are read only here.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import QdrantClient

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.embedding import Embedder
from ledger_wizard.retrieval.rerank import Reranker
from ledger_wizard.retrieval.search import MODES, Mode, RetrievalResult, retrieve

DATASET = Path(__file__).resolve().parents[3] / "evaluation" / "retrieval_queries.json"
CONFIGS: tuple[tuple[Mode, bool], ...] = tuple((m, r) for m in MODES for r in (False, True))
RECALL_AT = (1, 3, 5)


@dataclass(frozen=True)
class EvalQuery:
    id: str
    scenario: str
    category: str
    query: str
    relevant: tuple[str, ...]
    doc_type: str | None = None


@dataclass
class ConfigReport:
    name: str
    ranked_queries: int = 0
    recall: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    by_category: dict[str, float] = field(default_factory=dict)  # MRR per category
    misses: list[str] = field(default_factory=list)  # query ids without a relevant document in the results
    filter_violations: int = 0
    no_relevant_queries: int = 0
    no_relevant_returned: int = 0  # of those, how many still returned at least one result
    no_relevant_top_score: float | None = None  # mean top score on no-relevant queries
    relevant_top_score: float | None = None  # mean top score on ranked queries, for comparison
    latency_ms: dict[str, float] = field(default_factory=dict)  # median / p95 total, mean retrieval / rerank


def config_name(mode: Mode, rerank: bool) -> str:
    return f"{mode}+rerank" if rerank else mode


def load_queries(path: Path = DATASET) -> list[EvalQuery]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = [
        EvalQuery(q["id"], q["scenario"], q["category"], q["query"], tuple(q["relevant"]), q.get("doc_type"))
        for q in raw["queries"]
    ]
    ids = [q.id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate query ids in the evaluation dataset")
    return queries


def ranked_documents(result: RetrievalResult) -> list[str]:
    """Document ids in rank order, each once (its best chunk)."""
    docs: list[str] = []
    for h in result.hits:
        if h.hit.doc_id not in docs:
            docs.append(h.hit.doc_id)
    return docs


def recall_at(docs: list[str], relevant: tuple[str, ...], k: int) -> float:
    return len(set(docs[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(docs: list[str], relevant: tuple[str, ...]) -> float:
    return next((1.0 / i for i, d in enumerate(docs, 1) if d in relevant), 0.0)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def evaluate(
    client: QdrantClient,
    embedder: Embedder,
    reranker: Reranker,
    queries: list[EvalQuery],
    scenarios: dict[str, Scenario],
    top_k: int = 5,
    candidates: int = 20,
    rrf_k: int = 60,
    repeats: int = 3,
) -> list[ConfigReport]:
    """Run every query through every configuration; the scenarios must already be indexed."""
    for q in queries:
        known = {d.doc_id for d in scenarios[q.scenario].documents}
        if not set(q.relevant) <= known:
            raise ValueError(f"{q.id}: unknown relevant document(s) {sorted(set(q.relevant) - known)}")

    def run(q: EvalQuery, mode: Mode, rerank: bool) -> RetrievalResult:
        return retrieve(
            client,
            embedder,
            scenarios[q.scenario],
            q.query,
            mode,
            top_k,
            candidates,
            q.doc_type,
            reranker if rerank else None,
            rrf_k,
        )

    reports = []
    for mode, rerank in CONFIGS:
        run(queries[0], mode, rerank)  # warm-up, not measured
        report = ConfigReport(config_name(mode, rerank))
        rr_all: list[float] = []
        rr_by_cat: dict[str, list[float]] = {}
        recalls: dict[int, list[float]] = {k: [] for k in RECALL_AT}
        totals, retrieval, rerank_ms = [], [], []
        top_none: list[float] = []
        top_rel: list[float] = []
        for q in queries:
            runs = [run(q, mode, rerank) for _ in range(repeats)]
            result = runs[0]
            totals.append(statistics.median(r.timings_ms["total"] for r in runs))
            retrieval.append(statistics.median(r.timings_ms["retrieval"] for r in runs))
            rerank_ms.append(statistics.median(r.timings_ms.get("rerank", 0.0) for r in runs))
            if q.doc_type is not None:
                report.filter_violations += sum(h.hit.doc_type != q.doc_type for h in result.hits)
            top = result.hits[0].score if result.hits else None
            if not q.relevant:
                report.no_relevant_queries += 1
                report.no_relevant_returned += bool(result.hits)
                if top is not None:
                    top_none.append(top)
                continue
            docs = ranked_documents(result)
            rr = reciprocal_rank(docs, q.relevant)
            rr_all.append(rr)
            rr_by_cat.setdefault(q.category, []).append(rr)
            for k in RECALL_AT:
                recalls[k].append(recall_at(docs, q.relevant, k))
            if rr == 0.0:
                report.misses.append(q.id)
            if top is not None:
                top_rel.append(top)
        report.ranked_queries = len(rr_all)
        report.recall = {k: round(statistics.fmean(v), 4) for k, v in recalls.items()}
        report.mrr = round(statistics.fmean(rr_all), 4)
        report.by_category = {c: round(statistics.fmean(v), 4) for c, v in sorted(rr_by_cat.items())}
        report.no_relevant_top_score = _mean(top_none)
        report.relevant_top_score = _mean(top_rel)
        report.latency_ms = {
            "median_total": round(statistics.median(totals), 1),
            "p95_total": round(_percentile(totals, 0.95), 1),
            "mean_retrieval": round(statistics.fmean(retrieval), 1),
            "mean_rerank": round(statistics.fmean(rerank_ms), 1),
        }
        reports.append(report)
    return reports


def format_report(reports: list[ConfigReport], top_k: int, candidates: int) -> str:
    """Plain-text tables (ASCII only) for the CLI and the documentation."""
    lines = [
        f"Ranked queries: {reports[0].ranked_queries} | top-k {top_k} | candidates {candidates}",
        "",
        f"{'config':<15}{'R@1':>7}{'R@3':>7}{'R@5':>7}{'MRR':>7}{'misses':>8}{'filter err':>11}"
        f"{'median ms':>11}{'p95 ms':>9}{'rerank ms':>11}",
    ]
    for r in reports:
        lines.append(
            f"{r.name:<15}{r.recall[1]:>7.3f}{r.recall[3]:>7.3f}{r.recall[5]:>7.3f}{r.mrr:>7.3f}"
            f"{len(r.misses):>8}{r.filter_violations:>11}{r.latency_ms['median_total']:>11.1f}"
            f"{r.latency_ms['p95_total']:>9.1f}{r.latency_ms['mean_rerank']:>11.1f}"
        )
    categories = list(reports[0].by_category)
    lines += ["", "MRR by category", f"{'config':<15}" + "".join(f"{c[:16]:>18}" for c in categories)]
    lines += [f"{r.name:<15}" + "".join(f"{r.by_category[c]:>18.3f}" for c in categories) for r in reports]
    lines += [
        "",
        "Queries without a relevant document (behaviour, not a ranking metric)",
        f"{'config':<15}{'returned':>10}{'top score (none)':>18}{'top score (ranked)':>20}",
    ]
    for r in reports:
        none = "-" if r.no_relevant_top_score is None else f"{r.no_relevant_top_score:.3f}"
        rel = "-" if r.relevant_top_score is None else f"{r.relevant_top_score:.3f}"
        lines.append(f"{r.name:<15}{f'{r.no_relevant_returned}/{r.no_relevant_queries}':>10}{none:>18}{rel:>20}")
    lines += ["", "Misses (no relevant document in the top-k):"]
    lines += [f"  {r.name}: {', '.join(r.misses) or '-'}" for r in reports]
    return "\n".join(lines)
