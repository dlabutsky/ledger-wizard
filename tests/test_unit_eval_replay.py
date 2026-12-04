"""Unit tests: replay and native-to-LangGraph parity of recorded RAG evaluation reports (exact, diagnostic or not reproduced; trajectories; aggregate citation verdicts; replay spans) and their CLI."""

import copy
import json
from types import SimpleNamespace

import pytest
from eval_support import (
    AGENTIC,
    EMBEDDER,
    EVAL_SCENARIOS,
    LANGGRAPH,
    RERANKER,
    FakeLiveClient,
    NoRetries,
    Unconvertible,
    run_eval,
)
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from rag_support import INVOICE, ranked

from ledger_wizard import telemetry
from ledger_wizard.config import Settings
from ledger_wizard.provenance import sha256_text
from ledger_wizard.rag import agentic, cli, evaluation
from ledger_wizard.rag.evaluation import RecordingClient, ReplayClient, RunConfig, replay_report, revalidate_report
from ledger_wizard.rag.generation import ExtractiveMockClient

pytestmark = pytest.mark.unit


def replay(report):
    return replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())


def parity(report):
    return evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())


def test_replay_client_returns_recorded_calls_in_order_then_raises():
    ok = RecordingClient(FakeLiveClient())
    ok.create(system="s", messages=[], tools=[])
    replay = ReplayClient(ok.calls + [{"request": {}, "error": "TimeoutError: slow"}], "m")
    assert replay.create(system="s", messages=[], tools=[]).usage.input_tokens == 1200
    with pytest.raises(RuntimeError, match="recorded failure: TimeoutError: slow"):
        replay.create(system="s", messages=[], tools=[])
    with pytest.raises(RuntimeError, match="no recorded response left"):
        replay.create(system="s", messages=[], tools=[])


def test_replay_of_unchanged_inputs_is_exact(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset)
    out = replay(report)
    assert out["counts"] == {"exact": 2, "diagnostic": 0, "not_reproduced": 0}
    assert out["questions"][0]["replayed_result"]["outcome"] == "answered"


def test_replay_of_a_recorded_api_failure(tmp_path, dataset, stubbed):
    report, _ = run_eval(
        tmp_path, dataset, RunConfig(generation="live"), lambda: FakeLiveClient(error=TimeoutError("t"))
    )
    assert replay(report)["questions"][0]["status"] == "exact"  # same request, same failure outcome


def test_changed_request_makes_a_diagnostic_replay_even_with_the_same_answer(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset)
    report["questions"][0]["model_calls"][0]["request"]["system"] = "an older prompt"
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"] == [
        "model request differs (prompt, tools, question or sources changed)"
    ]


def test_same_request_but_different_result_is_not_reproduced(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset)
    report["questions"][0]["result"]["citations"][0]["verified"] = False
    q = replay(report)["questions"][0]
    assert q["status"] == "not_reproduced" and q["differences"] == ["result differs: citations"]


def test_model_call_count_mismatches_are_diagnostic(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset)
    report["questions"][0]["model_calls"] = []  # pretend the recording made no call
    assert replay(report)["questions"][0]["differences"][0] == (
        "the recorded run made no model call, the replay needed one"
    )
    report, _ = run_eval(tmp_path, dataset)
    stubbed.hits = []  # now retrieval finds nothing: the pipeline abstains without a call
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"][0] == (
        "the replay made no model call (retrieval or context differ)"
    )


def test_pipeline_abstention_without_a_call_replays_exactly(tmp_path, dataset, stubbed):
    stubbed.hits = []
    report, _ = run_eval(tmp_path, dataset)
    assert report["questions"][0]["model_calls"] == [] and replay(report)["counts"]["exact"] == 2


def test_revalidation_reports_changed_verdicts_only(tmp_path, dataset, stubbed):
    stubbed.hits = [ranked("D001", 0, len(INVOICE), 1)]
    report, _ = run_eval(tmp_path, dataset)
    out = revalidate_report(report, EVAL_SCENARIOS)
    assert out["changed"] == [] and out["revalidated"] == 2
    assert out["questions"][1]["verified_now"] == []  # the abstention had nothing to check
    changed = SimpleNamespace(name="s1", documents=[SimpleNamespace(doc_id="D001", text=INVOICE.replace("800", "900"))])
    assert revalidate_report(report, {"s1": changed})["changed"] == ["q-total"]
    report["questions"][0]["result"]["decided_by"] = "pipeline"
    assert revalidate_report(report, EVAL_SCENARIOS)["questions"][0]["note"] == "no model answer to check"


def test_cli_replay(cli_env, capsys):
    cli_env.counts = {"exact": 1, "diagnostic": 1, "not_reproduced": 0}
    assert cli.main(["replay", str(cli_env.report), "--save"]) == 1  # one diagnostic replay
    out = capsys.readouterr().out
    assert "a: exact\n" in out and "b: diagnostic (model request differs)" in out
    assert cli_env.replays == [(RERANKER, ["s1", "s2"])]
    assert (cli_env.report.parent / "saved.replay.json").exists()
    cli_env.counts = {"exact": 2, "diagnostic": 0, "not_reproduced": 0}
    assert cli.main(["replay", str(cli_env.report)]) == 0


def test_cli_replay_without_reranker(cli_env, tmp_path):
    report = tmp_path / "no_rerank.json"
    report.write_text(json.dumps({"config": {"rerank": False}, "questions": [{"scenario": "s1"}]}), encoding="utf-8")
    cli.main(["replay", str(report)])
    assert cli_env.replays[-1][0] is None


def test_cli_revalidate(cli_env, capsys):
    assert cli.main(["revalidate", str(cli_env.report)]) == 0
    assert "verdicts changed: none" in capsys.readouterr().out
    cli_env.changed = ["a"]
    assert cli.main(["revalidate", str(cli_env.report)]) == 1


def test_agentic_replay_compares_every_call(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    assert replay(report)["counts"]["exact"] == 2
    report["questions"][0]["model_calls"] = report["questions"][0]["model_calls"][:2]  # one recorded call fewer
    q = replay(report)["questions"][0]
    assert q["status"] == "diagnostic" and q["differences"][0] == (
        "number of model calls differs (recorded 2, replayed 3)"
    )
    report, _ = run_eval(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    report["questions"][1]["model_calls"][1]["request"]["messages"][0]["content"] = "an edited question"
    assert replay(report)["questions"][1]["differences"][0] == (
        "model request differs (prompt, tools, question or sources changed)"
    )


def test_langgraph_runs_share_the_report_format_and_replay_exactly(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, LANGGRAPH, factory=agentic.AgenticMockClient)
    assert report["config"]["pipeline"] == "langgraph" and report["prompt_sha256"] == sha256_text(
        agentic.AGENT_SYSTEM_PROMPT
    )
    first = report["questions"][0]
    assert first["result"]["pipeline"] == "langgraph" and first["result"]["events"][-1]["node"] == "finalize"
    assert len(first["model_calls"]) == 3 and report["grading"]["per_question"]["q-total"]["retrieval_calls"] == 2
    assert replay(report)["counts"]["exact"] == 2


def test_multi_agent_runs_share_the_report_format_budgets_and_exact_replay(tmp_path, dataset, stubbed):
    from ledger_wizard.rag.multi_agent import (
        REVIEW_TOOL,
        REVIEWER_SYSTEM_PROMPT,
        MultiAgentMockClient,
        revision_instruction,
    )

    config = RunConfig(
        pipeline="multi_agent", max_llm_calls=10, max_searches=6, token_budget=40_000, context_budget=4000
    )
    report, _ = run_eval(tmp_path, dataset, config, factory=MultiAgentMockClient)
    both = 2 * chr(10)  # the researcher and reviewer prompts and the revision instruction
    assert report["prompt_sha256"] == sha256_text(
        agentic.AGENT_SYSTEM_PROMPT + both + REVIEWER_SYSTEM_PROMPT + both + revision_instruction()
    )
    assert report["tool_sha256"] == sha256_text(json.dumps([*agentic.TOOLS, REVIEW_TOOL], sort_keys=True))
    assert report["manifest"]["recorded"]["agent"] == {"max_llm_calls": 10, "max_searches": 6, "token_budget": 40_000}
    first = report["questions"][0]
    assert first["result"]["pipeline"] == "multi_agent" and first["result"]["limits"]["max_model_calls"] == 10
    assert [c["request"]["system"] == REVIEWER_SYSTEM_PROMPT for c in first["model_calls"]] == [False] * 3 + [True]
    assert first["result"]["termination"] == "accepted" and first["result"]["llm_calls"] == 4
    assert replay(report)["counts"]["exact"] == 2  # both roles replay from the one recorded transport
    assert evaluation.recorded_manifest({k: v for k, v in report.items() if k != "manifest"})["recorded"]["agent"] == {
        "max_llm_calls": 10,
        "max_searches": 6,
        "token_budget": 40_000,
    }


@pytest.mark.parametrize("change", ["review", "candidate", "handoff", "published", "route", "usage", "limits"])
def test_multi_agent_replay_detects_a_changed_workflow_record(tmp_path, dataset, stubbed, change):
    """Replay compares the whole workflow record, not only the final answer; timing is excluded."""
    from ledger_wizard.rag.multi_agent import MultiAgentMockClient

    report, _ = run_eval(
        tmp_path, dataset, RunConfig(pipeline="multi_agent", max_llm_calls=10), factory=MultiAgentMockClient
    )
    recorded = json.loads(json.dumps(report))
    res = recorded["questions"][0]["result"]
    res["usage_by_role"]["total"]["latency_ms"] = 123456.0  # timing: never a difference
    res["timings_ms"]["total"] = 999999.0
    assert replay(json.loads(json.dumps(recorded)))["counts"]["exact"] == 2
    edit = {
        "review": lambda r: r["reviews"][0].update(decision="hold"),
        "candidate": lambda r: r["candidates"][0].update(citation_state="failed"),
        "handoff": lambda r: r["handoffs"].pop(),
        "published": lambda r: r.update(published=False),
        "route": lambda r: r["route"].append("prepare_revision"),
        "usage": lambda r: r["usage_by_role"]["reviewer"].update(output_tokens=1),
        "limits": lambda r: r["limits"].update(max_revisions=2),
    }
    edit[change](res)
    q = replay(recorded)["questions"][0]
    assert (q["status"], q["differences"]) == ("not_reproduced", ["result differs: workflow"])


def test_other_pipelines_keep_their_replay_verdicts():
    plain = {
        "outcome": "answered",
        "decided_by": "model",
        "answer": None,
        "citations": [],
        "citation_problems": [],
        "pipeline": "langgraph",
        "citation_state": "no_citations",
    }
    assert "workflow" not in evaluation._verdicts(plain)


def test_normalize_request_removes_only_langchain_serialization_differences():
    request = {
        "system": "s",
        "tools": [1],
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "plain text"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "caller": {"type": "direct"}}]},
        ],
    }
    assert evaluation.normalize_request(request) == {
        "system": "s",
        "tools": [1],
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "text", "text": "plain text"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t"}]},
        ],
    }


@pytest.mark.parametrize(
    "block",
    [
        {"type": "tool_use", "id": "t", "caller": {"type": "code_execution_20250825"}},  # unexpected caller value
        {"type": "tool_use", "id": "t", "caller": {"type": "direct", "tool_id": "x"}},  # extra field inside it
        {"type": "text", "text": "x", "caller": {"type": "direct"}},  # caller on a block that is not tool use
        {"type": "tool_use", "id": "t", "caller": {"type": "direct"}, "extra": 1},  # another unexpected field
    ],
)
def test_unexpected_caller_values_and_fields_stay_visible(block):
    normalized = evaluation.normalize_request(
        {"system": "s", "tools": [], "messages": [{"role": "assistant", "content": [block]}]}
    )["messages"][0]["content"][0]
    assert normalized != {k: v for k, v in block.items() if k not in ("caller", "extra")}
    assert ("caller" in normalized) == (block.get("caller") != {"type": "direct"} or block["type"] != "tool_use")


def test_parity_separates_behaviour_from_request_reproduction(tmp_path, dataset, stubbed):
    native, _ = run_eval(tmp_path, dataset, AGENTIC, factory=agentic.AgenticMockClient)
    out = parity(json.loads(json.dumps(native)))
    assert out["counts"] == {
        "behavioural_parity": 2,
        "requests_structurally_identical": 2,
        "requests_equal_after_documented_normalization": 0,
        "requests_different": 0,
    }
    q = out["questions"][0]
    assert (q["tools_identical"], q["system_identical"], q["model_calls"]) == (True, True, [3, 3])
    assert q["events"][:3] == ["check_limits", "call_model", "run_searches"]
    echoed = json.loads(json.dumps(native))  # as if the native requests lacked LangChain's echoed `caller` field
    for call in echoed["questions"][0]["model_calls"]:
        for m in call["request"]["messages"]:
            if m["role"] == "assistant":
                m["content"][0]["caller"] = {"type": "direct"}
    assert parity(echoed)["questions"][0]["requests"] == "equal_after_documented_normalization"
    changed = json.loads(json.dumps(native))
    changed["questions"][0]["model_calls"][0]["request"]["system"] = "another prompt"
    changed["questions"][1]["result"]["answer"]["answer"] = "something else"
    first, second = parity(changed)["questions"]
    assert (first["requests"], first["system_identical"]) == ("different", False)
    assert (second["behaviour"], second["behaviour_differences"]) == ("different", ["answer"])


def test_parity_needs_a_native_agentic_report(tmp_path, dataset, stubbed):
    standard, _ = run_eval(tmp_path, dataset)
    with pytest.raises(ValueError, match="native Agentic RAG report"):
        parity(standard)
    none, _ = run_eval(
        tmp_path, dataset, RunConfig(pipeline="agentic", max_llm_calls=0), factory=agentic.AgenticMockClient
    )
    q = parity(none)["questions"][0]  # no model call on either side
    assert (q["model_calls"], q["tools_identical"], q["behaviour"]) == ([0, 0], True, "parity")


def test_cli_parity(cli_env, capsys, monkeypatch):
    out = {
        "compared": 2,
        "counts": {
            "behavioural_parity": 2,
            "requests_structurally_identical": 0,
            "requests_equal_after_documented_normalization": 2,
            "requests_different": 0,
        },
        "questions": [
            {
                "id": "a",
                "behaviour": "parity",
                "behaviour_differences": [],
                "requests": "equal_after_documented_normalization",
            },
            {"id": "b", "behaviour": "different", "behaviour_differences": ["answer"], "requests": "different"},
        ],
    }
    seen = []
    monkeypatch.setattr(
        cli, "parity_report", lambda report, client, emb, reranker, scenarios, settings: seen.append(reranker) or out
    )
    assert cli.main(["parity", str(cli_env.report), "--save"]) == 0
    text = capsys.readouterr().out
    assert "a: behaviour parity, requests equal_after_documented_normalization" in text
    assert (
        "behavioural parity 2/2 | request payloads structurally identical 0, equal after documented normalization 2"
        in text
        and "b: behaviour different" in text
    )
    assert seen == [RERANKER] and len(list(cli_env.report.parent.glob("saved.langgraph-parity-*.json"))) == 1
    out["counts"]["behavioural_parity"] = 1
    assert cli.main(["parity", str(cli_env.report)]) == 1

    def refuse(*a):
        raise ValueError("parity needs a native Agentic RAG report")

    monkeypatch.setattr(cli, "parity_report", refuse)
    assert cli.main(["parity", str(cli_env.report)]) == 2
    assert "native Agentic RAG report" in capsys.readouterr().err


def test_a_changed_aggregate_citation_verdict_is_never_an_exact_replay(tmp_path, dataset, stubbed):
    """The restricted-agentic c-injection pattern: an answer with an empty citation list, failed only through an
    answer-level citation problem. Changing that verdict alone must break the exact replay."""
    report, _ = run_eval(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    assert replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["counts"]["exact"] == 2
    entry = next(e for e in report["questions"] if e["result"]["citations"])
    altered = copy.deepcopy(report)
    target = next(e for e in altered["questions"] if e["id"] == entry["id"])
    target["result"] |= {
        "citations": [],
        "citation_problems": ["an answered response must cite at least one source"],
        "citation_state": "failed",
    }
    out = replay_report(altered, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    (q,) = [r for r in out["questions"] if r["id"] == entry["id"]]
    assert q["status"] == "not_reproduced" and "citation_state" in q["differences"][0]
    only_aggregate = copy.deepcopy(report)
    e = next(x for x in only_aggregate["questions"] if x["id"] == entry["id"])
    e["result"]["citation_problems"] = ["changed"]  # individual checks unchanged; only the answer-level verdict
    out = replay_report(only_aggregate, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    assert [r["status"] for r in out["questions"] if r["id"] == entry["id"]] == ["not_reproduced"]
    assert out["usage"]["incurred_now_usd"] == 0.0
    # the fake models report no cache: their revisions are unknown now, so not verified
    assert (out["provenance"]["status"], out["provenance"]["unverifiable"]) == (
        "partially_verifiable",
        ["embedding.revision", "reranker.revision"],
    )


def test_a_changed_aggregate_citation_verdict_breaks_behavioural_parity(tmp_path, dataset, stubbed):
    native, _ = run_eval(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)

    def parity(report):
        return evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())

    assert parity(copy.deepcopy(native))["counts"]["behavioural_parity"] == 2
    legacy = copy.deepcopy(native)  # reports before 8.2: no saved aggregate; derived from their own checks
    for e in legacy["questions"]:
        del e["result"]["citation_state"]
    assert parity(legacy)["counts"]["behavioural_parity"] == 2
    for field, value in (("citation_state", "no_citations"), ("citation_problems", ["must cite"])):
        altered = copy.deepcopy(native)
        altered["questions"][0]["result"][field] = value  # individual citation verdicts unchanged
        first = parity(altered)["questions"][0]
        assert (first["behaviour"], first["behaviour_differences"]) == ("different", [field])


class Broken(SpanExporter):
    def export(self, spans):
        raise OSError("disk full")

    def shutdown(self):
        pass


def test_failure_records_replay_honestly(tmp_path, dataset, stubbed, monkeypatch):
    report, _ = run_eval(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Unconvertible)
    # the replay feeds a well-formed message built from the recorded JSON, so the transport-object failure does
    # not recur: reported as not reproduced, never as exact
    (q,) = replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["questions"]
    assert q["status"] == "not_reproduced" and "failure" in q["differences"][0]
    real_answer = evaluation.answer

    def fails_after_response(*args, **options):
        real_answer(*args, **options)
        raise AttributeError("post-processing failed")

    monkeypatch.setattr(evaluation, "answer", fails_after_response)
    report, _ = run_eval(tmp_path / "again", dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    out = replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    assert out["counts"]["exact"] == 1 and out["usage"]["input_tokens"] == 1200  # recorded, not incurred
    assert out["usage"]["incurred_now_usd"] == 0.0
    altered = copy.deepcopy(report)
    altered["questions"][0]["result"]["failure"]["category"] = "api"
    (q,) = replay_report(altered, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["questions"]
    assert q["status"] == "not_reproduced" and "failure" in q["differences"][0]


@pytest.mark.parametrize(
    "config, factory",
    [
        (RunConfig(generation="live", max_calls=6), NoRetries),
        (RunConfig(pipeline="agentic", generation="live", max_calls=12), agentic.AgenticMockClient),
        (RunConfig(pipeline="langgraph", generation="live", max_calls=12), agentic.AgenticMockClient),
    ],
)
def test_replay_spans_claim_no_provider_request_and_no_new_usage(tmp_path, dataset, stubbed, config, factory):
    report, _ = run_eval(tmp_path, dataset, config, factory)
    plain = replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        traced = replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    finally:
        telemetry.shutdown()
    assert traced["counts"] == plain["counts"] == {"exact": 2, "diagnostic": 0, "not_reproduced": 0}
    spans = [telemetry.span_record(s) for s in exporter.get_finished_spans()]
    chats = [s for s in spans if "chat" in s["name"]]
    assert chats and all(s["name"].startswith("replay chat ") and s["kind"] == "internal" for s in chats)
    for s in spans:
        attrs = s["attributes"]
        assert attrs["ledgerwizard.execution"] == "replay" and attrs["ledgerwizard.recorded_generation"] == "live"
        assert not any(k.startswith("gen_ai.usage") for k in attrs) and attrs.get("gen_ai.provider.name") in (
            None,
            "ledgerwizard.replay",
        )
        assert "What is the total due?" not in str(attrs) and "SECRET-REFERENCE" not in str(attrs)
    roots = [s for s in spans if s["parent_id"] is None]
    assert any(
        "ledgerwizard.recorded_usage.input_tokens" in s["attributes"]
        or "ledgerwizard.recorded_est_cost_usd" in s["attributes"]
        for s in roots + chats
    )
    telemetry.configure(Broken())  # an exporter failure must not change the replay verdicts
    try:
        assert (
            replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["counts"] == plain["counts"]
        )
    finally:
        telemetry.shutdown()


def test_parity_spans_are_replays_too(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        out = evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    finally:
        telemetry.shutdown()
    assert out["counts"]["behavioural_parity"] == 2
    names = {s.name for s in exporter.get_finished_spans()}
    assert "replay chat claude-haiku-5-5" in names or any(n.startswith("replay chat ") for n in names)
    assert not any(n.startswith("chat ") for n in names)
    assert telemetry.replay_generation() is None  # the replay marker does not leak out


@pytest.mark.parametrize("config", [RunConfig(), RunConfig(pipeline="agentic")])
def test_replay_reports_a_separate_trajectory_verdict(tmp_path, dataset, stubbed, config):
    report, _ = run_eval(
        tmp_path, dataset, config, agentic.AgenticMockClient if config.pipeline == "agentic" else ExtractiveMockClient
    )
    plain = replay_report(report, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    assert plain["trajectory_counts"] == {"identical": 2, "different": 0, "partially_comparable": 0}
    changed = copy.deepcopy(report)
    target = changed["questions"][0]["result"]
    target["context"]["sources"] = target["context"]["sources"][:1]  # a metric input, not part of the request check
    if config.pipeline == "agentic":
        target["searches"][0]["delivered"] = []
    out = replay_report(changed, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["questions"][0]
    assert out["trajectory"] == "different" and "context" in out["trajectory_differences"]
    assert out["status"] in ("exact", "diagnostic", "not_reproduced")  # the request/result verdict stays separate


def test_historical_trajectories_are_compared_only_on_recorded_fields(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)
    old = copy.deepcopy(report)
    for e in old["questions"]:
        del e["result"]["undelivered"], e["result"]["tool_calls"]
        for s in e["result"]["searches"]:
            s.pop("undelivered", None)
    out = replay_report(old, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["questions"][0]
    assert out["trajectory"] == "partially_comparable"
    assert out["trajectory_not_recorded"] == ["undelivered", "tool_calls"]
    fewer = copy.deepcopy(report)
    fewer["questions"][0]["result"]["searches"] = fewer["questions"][0]["result"]["searches"][:1]
    assert replay_report(fewer, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())["questions"][0][
        "trajectory_differences"
    ] == ["searches"]
