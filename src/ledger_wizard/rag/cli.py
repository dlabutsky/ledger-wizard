"""``ledger-wizard-rag-eval``: run, replay or revalidate the RAG question-answering evaluation.

    ledger-wizard-rag-eval run [--top-k 5] [--candidates 20] [--mode hybrid] [--no-rerank] [--budget 3000]
                               [--ids ID,ID] [--max-calls 15] [--max-cost 0.10] [--out-dir DIR]
    ledger-wizard-rag-eval run --live --authorize-live-api-calls ...      (real Claude calls; costs apply)
    ledger-wizard-rag-eval replay REPORT.json [--save]                    (recorded responses, no API call)
    ledger-wizard-rag-eval revalidate REPORT.json                         (citations only, no models)

Mock generation is the default. Retrieval uses the real embedding model and reranker over an in-memory
Qdrant (never the server's collections). Reports are written outside Git (default ~/.ledgerwizard/rag_eval).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ledger_wizard.agent.llm import LiveClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.rag.evaluation import (
    DATASET,
    RunConfig,
    default_out_dir,
    load_questions,
    replay_report,
    revalidate_report,
    run_evaluation,
)
from ledger_wizard.rag.generation import ExtractiveMockClient
from ledger_wizard.retrieval.cli import connect_memory, load_embedder, load_reranker
from ledger_wizard.retrieval.store import index_scenario


def _index(scenario_names: set[str]):
    client, embedder = connect_memory(), load_embedder()
    scenarios = {n: load_scenario(n) for n in sorted(scenario_names)}
    for s in scenarios.values():
        index_scenario(client, embedder, s, payload_index=False)
    return client, embedder, scenarios


def _load_report(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-rag-eval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="ask every dataset question once (mock by default)")
    run.add_argument("--live", action="store_true", help="use the real model (needs --authorize-live-api-calls)")
    run.add_argument("--authorize-live-api-calls", action="store_true")
    run.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    run.add_argument("--no-rerank", action="store_true")
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--candidates", type=int, default=20)
    run.add_argument("--rrf-k", type=int, default=60)
    run.add_argument("--budget", type=int, default=3000, help="context budget in estimated tokens")
    run.add_argument("--max-calls", type=int, default=15)
    run.add_argument("--max-cost", type=float, default=0.10)
    run.add_argument("--ids", help="comma-separated question ids (default: all)")
    run.add_argument("--dataset", type=Path, default=DATASET)
    run.add_argument("--out-dir", type=Path, default=None)
    for name in ("replay", "revalidate"):
        p = sub.add_parser(name, help=f"{name} a saved report offline")
        p.add_argument("report", type=Path)
        if name == "replay":
            p.add_argument("--save", action="store_true", help="write the replay result next to the report")
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "revalidate":
        report = _load_report(args.report)
        out = revalidate_report(report, {n: load_scenario(n) for n in {e["scenario"] for e in report["questions"]}})
        print(f"revalidated {out['revalidated']} answer(s); verdicts changed: {', '.join(out['changed']) or 'none'}")
        return 1 if out["changed"] else 0

    if args.command == "replay":
        report = _load_report(args.report)
        client, embedder, scenarios = _index({e["scenario"] for e in report["questions"]})
        out = replay_report(report, client, embedder, load_reranker() if report["config"].get("rerank") else None,
                            scenarios, settings)
        for q in out["questions"]:
            print(f"{q['id']}: {q['status']}" + (f" ({'; '.join(q['differences'])})" if q["differences"] else ""))
        print(f"exact {out['counts']['exact']}, diagnostic {out['counts']['diagnostic']}, "
              f"not reproduced {out['counts']['not_reproduced']} of {out['replayed']}")
        if args.save:
            target = args.report.with_name(args.report.stem + ".replay.json")
            target.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"saved {target}")
        return 0 if out["counts"]["exact"] == out["replayed"] else 1

    if args.live and not args.authorize_live_api_calls:
        print("Live mode makes real Claude API calls: add --authorize-live-api-calls to confirm.", file=sys.stderr)
        return 2
    questions = load_questions(args.dataset)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    config = RunConfig(mode=args.mode, rerank=not args.no_rerank, top_k=args.top_k, candidates=args.candidates,
                       rrf_k=args.rrf_k, context_budget=args.budget, generation="live" if args.live else "mock",
                       max_calls=args.max_calls, max_cost_usd=args.max_cost)
    client, embedder, scenarios = _index({q.scenario for q in questions})

    def make_model_client():
        if config.generation == "mock":
            return ExtractiveMockClient()
        return LiveClient(settings, timeout_s=settings.rag_timeout_s, max_retries=settings.rag_max_retries)

    report, path = run_evaluation(client, embedder, load_reranker() if config.rerank else None, scenarios,
                                  questions, config, settings, make_model_client, args.dataset,
                                  args.out_dir or default_out_dir())
    s = report["grading"]["summary"]
    print(f"{len(report['questions'])} question(s), {report['api_calls']} API call(s), est. cost "
          f"${report['total_estimated_cost_usd']:.6f}{' | stopped: ' + report['stopped'] if report['stopped'] else ''}")
    print(f"status acceptable {s['status_acceptable']}/{s['questions']} | sources retrieved "
          f"{s['required_sources_retrieved']} | in context {s['required_sources_in_context']} | citations verified "
          f"{s['citations_all_verified']}, abstentions without citations {s['citation_free_abstentions']}, failed "
          f"{s['citations_failed']} | answer correctness: {s['answer_correctness']}")
    print(f"report: {path}")
    return 0
