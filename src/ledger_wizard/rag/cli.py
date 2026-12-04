"""``ledger-wizard-rag-eval``: run, compare, replay or revalidate the RAG question-answering evaluation.

    ledger-wizard-rag-eval run [--pipeline standard|agentic|langgraph|multi_agent] [--top-k 5] [--candidates 20] [--mode hybrid]
                               [--no-rerank] [--budget 3000] [--ids ID,ID] [--max-calls 15] [--max-cost 0.10]
                               [--max-llm-calls 6] [--max-searches 5] [--token-budget 30000] [--out-dir DIR]
    ledger-wizard-rag-eval compare [same options, without --pipeline/--top-k] [--baseline REPORT.json]
                                   (standard vs agentic, top-k 5 and 1; a recorded standard top-k 5 report
                                    can stand in for that configuration instead of being run again)
    ledger-wizard-rag-eval run|compare --live --authorize-live-api-calls ...   (real Claude calls; costs apply)
    ledger-wizard-rag-eval replay REPORT.json [--save]                       (recorded responses, no API call)
    ledger-wizard-rag-eval revalidate REPORT.json                            (citations only, no models)
    ledger-wizard-rag-eval parity AGENTIC_REPORT.json [--save]  (native recorded responses through LangGraph, no API)
    ledger-wizard-rag-eval run --pipeline langgraph --retrieval mcp [--trace] ...  (retrieval over the stdio MCP
                               server, one connection per question; --trace writes local OpenTelemetry spans)
    ledger-wizard-rag-eval judge REPORT.json [REPORT.json ...] [--ids ID,ID] [--judge-model M] [--max-calls 60]
                                 [--max-cost 0.05] [--timeout 60] [--max-tokens 512] [--out-dir DIR]
                                 [--live --authorize-live-api-calls]   (LLM judge over saved answers; mock default)

Mock generation is the default (Standard RAG: ``ExtractiveMockClient``; Agentic RAG: ``AgenticMockClient``;
multi-agent: ``MultiAgentMockClient``, both roles).
Retrieval uses the real embedding model and reranker over an in-memory Qdrant (never the server's
collections). ``--max-calls``/``--max-cost`` cover the whole run (all new runs for ``compare``) and are checked
before each question, not before each API call; the cost limit
is checked against an estimate from the configured prices, not a provider billing limit. Live calls are never
retried automatically (SDK retries 0, RAG timeout). An API error stops the run (``compare``: all of it).
Reports are written outside Git (default ~/.ledgerwizard/rag_eval).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import sys
from pathlib import Path

from ledger_wizard import telemetry
from ledger_wizard.agent.llm import LiveClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.observability import default_dir as default_telemetry_dir
from ledger_wizard.rag.agentic import AgenticMockClient
from ledger_wizard.rag.evals.analysis import historical_comparison
from ledger_wizard.rag.evals.annotations import load_annotation_dir
from ledger_wizard.rag.evals.dataset import GitHistory, ReferenceMismatch
from ledger_wizard.rag.evals.judge_runner import (
    MOCK_JUDGE_MODEL,
    JudgeConfig,
    MockJudgeClient,
    judge_settings,
    run_judge,
)
from ledger_wizard.rag.evaluation import (
    DATASET,
    PersistenceError,
    RunConfig,
    default_out_dir,
    load_questions,
    parity_report,
    replay_report,
    revalidate_report,
    run_comparison,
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


def _summary_line(s: dict) -> str:
    of = f"/{s['required_sources_questions']}" if "required_sources_questions" in s else ""
    return (
        f"status acceptable {s['status_acceptable']}/{s['questions']} | sources retrieved "
        f"{s['required_sources_retrieved']}{of} | in context {s['required_sources_in_context']}{of} | "
        "citations verified "
        f"{s['citations_all_verified']}, abstentions without citations {s['citation_free_abstentions']}, failed "
        f"{s['citations_failed']} | answer correctness: {s['answer_correctness']}"
    )


def _mcp_backend(config: RunConfig):
    """One stdio MCP server connection per question run, bound to the run's retrieval configuration."""
    from ledger_wizard.mcp_retrieval.client import McpRetrieval, expected_config, server_parameters

    expected = expected_config(
        mode=config.mode,
        top_k=config.top_k,
        candidates=config.candidates,
        rrf_k=config.rrf_k,
        rerank=config.rerank,
        index="memory",
    )
    return lambda scenario: McpRetrieval(server_parameters(scenario.name, expected), scenario, expected)


def _judge(args: argparse.Namespace, settings: Settings) -> int:
    if args.live and not args.authorize_live_api_calls:
        print("Live judging makes real Claude API calls: add --authorize-live-api-calls to confirm.", file=sys.stderr)
        return 2
    config = JudgeConfig(
        model=(args.judge_model or settings.model) if args.live else MOCK_JUDGE_MODEL,
        generation="live" if args.live else "mock",
        max_calls=args.max_calls,
        max_cost_usd=args.max_cost,
        timeout_s=args.timeout,
        max_tokens=args.max_tokens,
        thinking=settings.thinking,
        effort=settings.effort,
        ids=tuple(args.ids.split(",")) if args.ids else None,
    )

    def make_client():
        if config.generation == "live":
            return LiveClient(
                judge_settings(settings, config), timeout_s=config.timeout_s, max_retries=config.sdk_max_retries
            )
        return MockJudgeClient()

    runs = [
        (str(r).split("=", 1)[0], Path(str(r).split("=", 1)[1])) if "=" in str(r) else (Path(r).stem, Path(r))
        for r in args.reports
    ]
    try:
        report, path = run_judge(
            runs,
            args.dataset,
            config,
            settings,
            make_client,
            args.out_dir or default_out_dir(),
            GitHistory(args.dataset),
        )
    except (ReferenceMismatch, PersistenceError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    counts = {
        s: sum(r["status"] == s for r in report["results"])
        for s in ("verdict", "invalid_response", "provider_failure", "refused", "integration_failure")
    }
    print(
        f"judge {config.model} ({config.generation}): {counts['verdict']} verdict(s), {counts['invalid_response']} "
        f"invalid response(s), {counts['provider_failure']} provider failure(s), {len(report['skipped'])} skipped, "
        f"{len(report['not_run'])} not run | {report['usage']['logical_invocations']} invocation(s), est. "
        f"${report['usage']['est_cost_usd']:.6f}" + (f" | stopped: {report['stopped']}" if report["stopped"] else "")
    )
    print(f"report: {path}")
    return 1 if report.get("fatal") else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ledger-wizard-rag-eval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--live", action="store_true", help="use the real model (needs --authorize-live-api-calls)")
    shared.add_argument("--authorize-live-api-calls", action="store_true")
    shared.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    shared.add_argument("--no-rerank", action="store_true")
    shared.add_argument("--candidates", type=int, default=20)
    shared.add_argument("--rrf-k", type=int, default=60)
    shared.add_argument("--budget", type=int, default=3000, help="context budget in estimated tokens")
    shared.add_argument("--max-calls", type=int, default=15, help="API calls for the whole run (live)")
    shared.add_argument("--max-cost", type=float, default=0.10)
    shared.add_argument("--max-llm-calls", type=int, default=6, help="agentic: model calls per question")
    shared.add_argument("--max-searches", type=int, default=5, help="agentic: searches per question")
    shared.add_argument("--token-budget", type=int, default=30_000, help="agentic: API tokens per question (soft)")
    shared.add_argument("--ids", help="comma-separated question ids (default: all)")
    shared.add_argument("--dataset", type=Path, default=DATASET)
    shared.add_argument("--out-dir", type=Path, default=None)
    run = sub.add_parser("run", parents=[shared], help="ask every dataset question once (mock by default)")
    run.add_argument("--pipeline", choices=["standard", "agentic", "langgraph", "multi_agent"], default="standard")
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument(
        "--retrieval",
        choices=["local", "mcp"],
        default="local",
        help="LangGraph only: retrieval in process or over the stdio MCP server",
    )
    run.add_argument(
        "--trace",
        action="store_true",
        help="record local OpenTelemetry spans (JSON lines in ~/.ledgerwizard/telemetry)",
    )
    compare = sub.add_parser("compare", parents=[shared], help="Standard vs Agentic RAG at top-k 5 and top-k 1")
    compare.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="recorded Standard RAG report (top-k 5) to reuse instead of running it again",
    )
    analyze = sub.add_parser("analyze", help="re-analyze saved reports offline (no retrieval, no model call)")
    analyze.add_argument("reports", type=Path, nargs="+", help="saved *_rag_eval.json reports (LABEL=PATH or PATH)")
    analyze.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="directory of annotation sets (default: <reports dir>/annotations)",
    )
    analyze.add_argument("--out", type=Path, default=None, help="write the analysis JSON here")
    analyze.add_argument("--dataset", type=Path, default=DATASET)
    analyze.add_argument(
        "--regrade",
        action="store_true",
        help="grade reports whose references changed under the supplied dataset (labelled regraded)",
    )
    judge = sub.add_parser("judge", help="LLM judge over saved answers (mock by default; bounded)")
    judge.add_argument("reports", type=Path, nargs="+", help="saved *_rag_eval.json reports (LABEL=PATH or PATH)")
    judge.add_argument("--ids", help="comma-separated question ids (default: all eligible)")
    judge.add_argument("--judge-model", default=None, help="live judge model (default: the configured model)")
    judge.add_argument("--live", action="store_true", help="real judge calls (needs --authorize-live-api-calls)")
    judge.add_argument("--authorize-live-api-calls", action="store_true")
    judge.add_argument("--max-calls", type=int, default=60, help="judge invocations across all reports")
    judge.add_argument("--max-cost", type=float, default=0.05, help="estimated USD across all reports (live)")
    judge.add_argument("--timeout", type=float, default=60.0)
    judge.add_argument("--max-tokens", type=int, default=512)
    judge.add_argument("--dataset", type=Path, default=DATASET)
    judge.add_argument("--out-dir", type=Path, default=None)
    for name in ("replay", "revalidate", "parity"):
        p = sub.add_parser(name, help=f"{name} a saved report offline")
        p.add_argument("report", type=Path)
        if name in ("replay", "parity"):
            p.add_argument("--save", action="store_true", help="write the replay result next to the report")
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "analyze":
        runs = [
            (str(r).split("=", 1)[0], Path(str(r).split("=", 1)[1])) if "=" in str(r) else (Path(r).stem, Path(r))
            for r in args.reports
        ]
        sets = load_annotation_dir(args.annotations or runs[0][1].parent / "annotations")
        try:
            out = historical_comparison(runs, args.dataset, sets, args.regrade, GitHistory(args.dataset))
        except ReferenceMismatch as exc:
            print(str(exc), file=sys.stderr)
            return 2
        for r in out["runs"]:
            sm, cov = r["status_match"], r["required_sources_in_context"]
            quality = (
                "; ".join(
                    f"{kind} ({q['evaluator']}): correct {q['n']}/{q['of']}"
                    for kind, qs in r["answer_quality"].items()
                    for q in qs
                )
                or "no annotations"
            )
            print(
                f"{r['label']}: references {r['references']}, status match {sm['n']}/{sm['of']}, required sources "
                f"in context {cov['n']}/{cov['of']}, {r['model_calls']} model calls, {r['input_tokens']:,}/"
                f"{r['output_tokens']:,} tokens, est. ${r['est_cost_usd']:.6f} (recorded) | {quality}"
            )
        for line in out["trade_offs"]:
            print(line)
        if args.out:
            args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"saved {args.out}")
        return 0

    if args.command == "judge":
        return _judge(args, settings)

    if args.command == "revalidate":
        report = _load_report(args.report)
        out = revalidate_report(report, {n: load_scenario(n) for n in {e["scenario"] for e in report["questions"]}})
        print(f"revalidated {out['revalidated']} answer(s); verdicts changed: {', '.join(out['changed']) or 'none'}")
        return 1 if out["changed"] else 0

    if args.command == "parity":
        report = _load_report(args.report)
        client, embedder, scenarios = _index({e["scenario"] for e in report["questions"]})
        try:
            out = parity_report(
                report,
                client,
                embedder,
                load_reranker() if report["config"].get("rerank") else None,
                scenarios,
                settings,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        for q in out["questions"]:
            print(
                f"{q['id']}: behaviour {q['behaviour']}, requests {q['requests']}"
                + (f" ({', '.join(q['behaviour_differences'])})" if q["behaviour_differences"] else "")
            )
        c = out["counts"]
        print(
            f"behavioural parity {c['behavioural_parity']}/{out['compared']} | request payloads structurally "
            f"identical {c['requests_structurally_identical']}, equal after documented normalization "
            f"{c['requests_equal_after_documented_normalization']}, "
            f"different {c['requests_different']}"
        )
        if args.save:
            stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H-%M-%S")  # never overwrite an earlier result
            target = args.report.with_name(f"{args.report.stem}.langgraph-parity-{stamp}.json")
            target.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"saved {target}")
        return 0 if c["behavioural_parity"] == out["compared"] else 1

    if args.command == "replay":
        report = _load_report(args.report)
        client, embedder, scenarios = _index({e["scenario"] for e in report["questions"]})
        out = replay_report(
            report, client, embedder, load_reranker() if report["config"].get("rerank") else None, scenarios, settings
        )
        for q in out["questions"]:
            print(f"{q['id']}: {q['status']}" + (f" ({'; '.join(q['differences'])})" if q["differences"] else ""))
        print(
            f"exact {out['counts']['exact']}, diagnostic {out['counts']['diagnostic']}, "
            f"not reproduced {out['counts']['not_reproduced']} of {out['replayed']}"
        )
        prov = out["provenance"]
        print(
            f"provenance: {prov['status'].replace('_', ' ')}"
            + (f" (not recorded: {', '.join(prov['unverifiable'])})" if prov["unverifiable"] else "")
            + (f"; differs: {', '.join(d['field'] for d in prov['differences'])}" if prov["differences"] else "")
        )
        print(
            f"recorded usage (not incurred now): {out['usage']['input_tokens']:,} in / "
            f"{out['usage']['output_tokens']:,} out tokens, est. ${out['usage']['est_cost_usd']:.6f}"
        )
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
    config = RunConfig(
        mode=args.mode,
        rerank=not args.no_rerank,
        top_k=getattr(args, "top_k", 5),
        candidates=args.candidates,
        rrf_k=args.rrf_k,
        context_budget=args.budget,
        generation="live" if args.live else "mock",
        max_calls=args.max_calls,
        max_cost_usd=args.max_cost,
        pipeline=getattr(args, "pipeline", "standard"),
        max_llm_calls=args.max_llm_calls,
        max_searches=args.max_searches,
        token_budget=args.token_budget,
    )
    retrieval = getattr(args, "retrieval", "local")
    if retrieval == "mcp" and config.pipeline != "langgraph":
        print("--retrieval mcp needs --pipeline langgraph.", file=sys.stderr)
        return 2
    config = dataclasses.replace(config, retrieval=retrieval)
    client, embedder, scenarios = _index({q.scenario for q in questions})

    def make_model_client(pipeline: str = config.pipeline):
        if config.generation == "live":
            return LiveClient(settings, timeout_s=settings.rag_timeout_s, max_retries=config.sdk_max_retries)
        if pipeline == "multi_agent":
            from ledger_wizard.rag.multi_agent import MultiAgentMockClient

            return MultiAgentMockClient()
        return AgenticMockClient() if pipeline in ("agentic", "langgraph") else ExtractiveMockClient()

    reranker = load_reranker() if config.rerank else None
    out_dir = args.out_dir or default_out_dir()
    if args.command == "compare":
        try:
            summary, path = run_comparison(
                client,
                embedder,
                reranker,
                scenarios,
                questions,
                config,
                settings,
                make_model_client,
                args.dataset,
                out_dir,
                baseline=args.baseline,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        for r in summary["runs"]:
            head = f"{r['setting']:<10} top-k {r['top_k']} {r['pipeline']:<8} | "
            if "not_run" in r:
                print(head + f"not run: {r['not_run']}")
                continue
            s = r["summary"]
            origin = f" (recorded baseline {r['recorded_baseline']})" if r.get("recorded_baseline") else ""
            print(
                head + f"{r['questions']} question(s){origin}, {s['llm_calls']:g} LLM call(s), "
                f"{s['retrieval_calls']:g} retrieval(s), {s['mean_unique_chunks']} chunks/question, "
                f"${s['cost_usd']:.6f}{' | stopped: ' + r['stopped'] if r['stopped'] else ''}"
            )
            print(f"    {_summary_line(s)}")
        print(f"comparison: {path}")
        return 1 if summary.get("stopped") else 0
    backend, extra, spans = (_mcp_backend(config) if retrieval == "mcp" else None), {}, None
    if getattr(args, "trace", False):
        spans = default_telemetry_dir() / f"{dt.datetime.now(dt.UTC).strftime('%Y-%m-%dT%H-%M-%S')}_eval_spans.jsonl"
        telemetry.configure(telemetry.JsonlSpanExporter(spans))
        extra = {"telemetry": {"spans_file": str(spans), "exporter": "local JSON lines"}}
    try:
        report, path = run_evaluation(
            client,
            embedder,
            reranker,
            scenarios,
            questions,
            config,
            settings,
            make_model_client,
            args.dataset,
            out_dir,
            retrieval_backend=backend,
            extra=extra,
        )
    finally:
        telemetry.shutdown()
    print(
        f"{config.pipeline} RAG: {len(report['questions'])} question(s), {report['api_calls']} API call(s), "
        f"est. cost "
        f"${report['total_estimated_cost_usd']:.6f}{' | stopped: ' + report['stopped'] if report['stopped'] else ''}"
    )
    print(_summary_line(report["grading"]["summary"]))
    print(f"report: {path}")
    return 0
