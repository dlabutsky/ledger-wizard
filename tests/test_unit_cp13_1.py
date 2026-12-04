"""Unit tests: Checkpoint 13.1 corrections (fake transports, scripted responses, synthetic reports; no API).

F1 usage on post-response failures and retry observability; F2 provenance applicability; F3 reference integrity;
F4 annotation identity; F5 replay telemetry; F6 judge contract; F7 evaluator attribution.
"""

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_unit_evals import CASES, ann, aset, dataset_file, entry, saved_report, verdict
from test_unit_rag import message, tool
from test_unit_rag_eval import (  # noqa: F401
    EMBEDDER,
    RERANKER,
    SCENARIOS,
    FakeLiveClient,
    dataset,
    run,
    stubbed,
)

from ledger_wizard import telemetry
from ledger_wizard.agent import llm
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, cli, evaluation
from ledger_wizard.rag.evals import analysis
from ledger_wizard.rag.evals import dataset as ds
from ledger_wizard.rag.evals.annotations import (
    AnnotationSet,
    WorkflowDecision,
    agreement,
    candidate_fingerprint,
    check_identity,
    load_decision_dir,
    report_candidates,
    report_fingerprint,
    summarize,
)
from ledger_wizard.rag.evals.judge import (
    JUDGE_SYSTEM_PROMPT,
    as_annotation_set,
    judge_answer,
    judge_report,
    judge_summary,
)
from ledger_wizard.rag.evals.usage import question_usage, recorded_transport, transport_attempts
from ledger_wizard.rag.evaluation import RunConfig, rag_manifest, recorded_manifest, replay_report
from ledger_wizard.rag.generation import ExtractiveMockClient

pytestmark = pytest.mark.unit
PRICES = {"input_per_mtok": 0.1, "output_per_mtok": 0.5}


class Unconvertible:
    """A provider response arrives (and is recorded), but has no usage/content the pipeline can process."""

    model = "claude-haiku-5-5"
    max_retries = 0

    def create(self, *, system, messages, tools):
        good = message(tool({"status": "insufficient_evidence", "answer": "n/a", "citations": []}))
        return SimpleNamespace(model_dump=lambda mode: good.model_dump(mode=mode))


class Retrying(FakeLiveClient):
    max_retries = 2


class NoRetries(FakeLiveClient):
    max_retries = 0


# ------------------------------------------------------------------------------------------------ F1


def test_a_standard_rag_failure_after_the_response_keeps_the_exchange_and_its_usage(tmp_path, dataset, stubbed):  # noqa: F811
    report, path = run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Unconvertible)
    (q,) = report["questions"]  # the failing question is in the report: nothing was discarded
    failure = q["result"]["failure"]
    assert (failure["category"], failure["stage"], failure["error_type"]) == (
        "model_integration",
        "after_provider_response",
        "AttributeError",
    )
    assert q["result"]["outcome"] == "generation_failed" and len(q["model_calls"]) == 1
    assert report["fatal"] and report["stopped"].startswith("model_integration failure on q-total: ")
    u = report["grading"]["per_question"]["q-total"]["usage"]
    assert (u["provider_responses"], u["conversion_failures"], u["input_tokens"], u["output_tokens"]) == (
        1,
        1,
        1200,
        80,
    )
    assert report["usage"]["input_tokens"] == 1200 and report["total_estimated_cost_usd"] == u["est_cost_usd"] > 0
    assert report["invocation_budget"] == {"limit": 6, "used": 1, "remaining": 5}
    assert (u["derived_transport_attempts"], u["transport_basis"]) == (
        1,
        "derived (upper bound): SDK retries 0 observed on the client",
    )
    assert u["observed_http_attempts"] is None and report["status"] == "stopped" and report["not_run"] == ["q-none"]
    assert json.loads(path.read_text(encoding="utf-8"))["questions"][0]["result"]["failure"] == failure


def test_a_post_response_failure_stops_the_whole_comparison(tmp_path, dataset, stubbed):  # noqa: F811
    summary, _ = evaluation.run_comparison(
        "qdrant",
        EMBEDDER,
        RERANKER,
        SCENARIOS,
        ds.load_questions(dataset),
        RunConfig(generation="live", max_calls=20, max_cost_usd=1.0),
        Settings(),
        lambda p: Unconvertible(),
        dataset,
        tmp_path / "out",
    )
    assert summary["runs"][0]["stopped"].startswith("model_integration failure")
    assert all(r.get("not_run", "").startswith("comparison stopped") for r in summary["runs"][1:])


@pytest.mark.parametrize(
    "scenario, category, stage",
    [
        ("before_any_call", "unexpected", "before_provider_response"),
        ("api_raised", "api", "before_provider_response"),
        ("limit", "invocation_limit", "before_provider_response"),
    ],
)
def test_failure_categories_are_preserved(tmp_path, dataset, stubbed, monkeypatch, scenario, category, stage):  # noqa: F811
    def fake_ask(client, embedder, reranker, sc, question, config, settings, recorder, generation, backend=None):
        if scenario == "api_raised":
            recorder.create(system="s", messages=[], tools=[])
        if scenario == "limit":
            raise evaluation.InvocationLimitExceeded("invocation limit 1 reached; the call was not sent")
        raise RuntimeError("boom")

    monkeypatch.setattr(evaluation, "_ask", fake_ask)
    factory = (lambda: FakeLiveClient(TimeoutError("slow"))) if scenario == "api_raised" else FakeLiveClient
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), factory)
    failure = report["questions"][0]["result"]["failure"]
    assert (failure["category"], failure["stage"]) == (category, stage) and report["fatal"]
    u = report["usage"]
    assert (u["input_tokens"], u["est_cost_usd"]) == (0, 0.0)  # nothing invented for failed or unsent requests
    assert u["failed_requests"] == (1 if scenario == "api_raised" else 0)


def test_an_interrupt_keeps_the_running_questions_exchanges(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    def interrupted(client, embedder, reranker, sc, question, config, settings, recorder, generation, backend=None):
        recorder.create(system="s", messages=[], tools=[])
        raise KeyboardInterrupt

    monkeypatch.setattr(evaluation, "_ask", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    (q,) = saved["questions"]
    assert q["result"]["failure"]["category"] == "interrupted" and len(q["model_calls"]) == 1
    assert saved["usage"]["input_tokens"] == 1200 and saved["invocation_budget"]["used"] == 1


def test_live_evaluation_refuses_sdk_retries_and_reports_what_is_observable(tmp_path, dataset, stubbed):  # noqa: F811
    with pytest.raises(ValueError, match="requires SDK retries 0; the client has max_retries=2"):
        run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Retrying)
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text(encoding="utf-8"))
    assert saved["questions"] == [] and saved["api_calls"] == 0  # refused before any call
    ok, _ = run(tmp_path / "ok", dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    assert ok["transport"] == {
        "sdk_max_retries": 0,
        "configured_sdk_max_retries": 0,
        "basis": "observed on the SDK client",
    }
    assert ok["usage"]["derived_transport_attempts"] == ok["usage"]["logical_invocations"] == 2
    assert ok["manifest"]["recorded"]["model"]["inference"]["observed_sdk_max_retries"] == 0
    unobservable, _ = run(tmp_path / "u", dataset, RunConfig(generation="live", max_calls=6), FakeLiveClient)
    assert unobservable["transport"]["basis"] == "not observable on this client"
    # not observable on the client: derived only from the configured value, and labelled so
    assert unobservable["grading"]["per_question"]["q-total"]["usage"]["transport_basis"] == (
        "derived (upper bound): SDK retries 0 configured; not observed on the client"
    )
    assert unobservable["manifest"]["recorded"]["model"]["inference"]["observed_sdk_max_retries"] is None
    mock, _ = run(tmp_path / "m", dataset)
    assert (
        mock["usage"]["derived_transport_attempts"] == 0
        and mock["transport"]["basis"] == "no transport: stand-in model"
    )


def test_the_live_client_exposes_the_sdks_retry_setting(monkeypatch):
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: SimpleNamespace(**options))
    assert llm.LiveClient(Settings(), timeout_s=60, max_retries=0).max_retries == 0
    assert evaluation.sdk_max_retries(SimpleNamespace(max_retries=True)) is None
    assert evaluation.sdk_max_retries(object()) is None


def test_recorded_transport_of_older_reports_and_derived_attempts():
    assert recorded_transport({"transport": {"sdk_max_retries": 0, "basis": "x"}})["basis"] == "x"
    assert recorded_transport({"config": {"generation": "mock"}})["basis"] == "no transport: stand-in model"
    assert recorded_transport({"config": {"generation": "live"}}) == {"sdk_max_retries": None, "basis": "not recorded"}
    configured = recorded_transport({"config": {"generation": "live", "sdk_max_retries": 0}})
    assert configured["basis"].startswith("configured in the report") and configured["sdk_max_retries"] is None
    assert configured["configured_sdk_max_retries"] == 0  # configured, never presented as observed
    assert transport_attempts(3, "replay", configured) == (
        3,
        "derived (upper bound): SDK retries 0 configured; not observed on the client",
    )
    assert transport_attempts(3, "live", {"sdk_max_retries": 2}) == (None, "unknown: SDK retries = 2")
    assert transport_attempts(3, "live", None) == (None, "unknown: SDK retries not recorded")


def test_failure_records_replay_honestly(tmp_path, dataset, stubbed, monkeypatch):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(generation="live", max_calls=6), Unconvertible)
    # the replay feeds a well-formed message built from the recorded JSON, so the transport-object failure does
    # not recur: reported as not reproduced, never as exact
    (q,) = replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["questions"]
    assert q["status"] == "not_reproduced" and "failure" in q["differences"][0]
    real_ask = evaluation._ask

    def fails_after_response(*args):
        real_ask(*args)
        raise AttributeError("post-processing failed")

    monkeypatch.setattr(evaluation, "_ask", fails_after_response)
    report, _ = run(tmp_path / "again", dataset, RunConfig(generation="live", max_calls=6), NoRetries)
    out = replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    assert out["counts"]["exact"] == 1 and out["usage"]["input_tokens"] == 1200  # recorded, not incurred
    assert out["usage"]["incurred_now_usd"] == 0.0
    altered = copy.deepcopy(report)
    altered["questions"][0]["result"]["failure"]["category"] = "api"
    (q,) = replay_report(altered, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["questions"]
    assert q["status"] == "not_reproduced" and "failure" in q["differences"][0]


def test_post_response_failure_records_count_as_conversion_failures():
    e = entry(
        calls=[{"request": {}, "response": {"usage": {"input_tokens": 10, "output_tokens": 1}}}],
        outcome="generation_failed",
        failure={"stage": "after_provider_response"},
    )
    assert question_usage(e, PRICES, "live")["conversion_failures"] == 1


# ------------------------------------------------------------------------------------------------ F2


def test_rag_manifests_record_verified_revisions_only_from_the_loaders_cache(tmp_path):
    root = tmp_path / "models--Org--rr"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("cc33", encoding="utf-8")
    (root / "snapshots" / "cc33").mkdir(parents=True)
    reranker = SimpleNamespace(model_name="Org/rr", cache_dir=tmp_path)
    cfg = {"pipeline": "standard", "rerank": True, "generation": "live", "sdk_max_retries": 0, "mode": "hybrid"}
    m = rag_manifest(cfg, Settings(), [], EMBEDDER, reranker)["recorded"]
    assert m["reranker"]["revision"] == "cc33" and m["embedding"]["revision"] is None  # fake embedder: no cache
    assert m["model"]["inference"]["configured_sdk_max_retries"] == 0
    off = rag_manifest(cfg | {"rerank": False, "generation": "mock"}, Settings(), [], SimpleNamespace(), None)
    assert off["recorded"]["reranker"] is None and off["recorded"]["embedding"]["name"] is None
    assert off["recorded"]["model"]["inference"]["configured_sdk_max_retries"] == "not_applicable"


def test_legacy_manifests_keep_unknown_facts_unknown(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
    legacy = {k: v for k, v in report.items() if k != "manifest"}
    legacy["config"] = {k: v for k, v in legacy["config"].items() if k not in ("embedding", "reranker")}
    rec = recorded_manifest(legacy)["recorded"]
    assert rec["embedding"] == {} and rec["reranker"] == {}  # used but not recorded: unknown, not "not applicable"
    assert rec["model"]["inference"]["configured_sdk_max_retries"] == "not_applicable"  # a mock run: no SDK call
    no_rerank = recorded_manifest(legacy | {"config": legacy["config"] | {"rerank": False}})["recorded"]
    assert no_rerank["reranker"] is None


# ------------------------------------------------------------------------------------------------ F3


def report_for(tmp_path, data, **extra):
    r = saved_report(
        entry(),
        entry(
            "q2",
            answer={"status": "insufficient_evidence", "answer": "n/a"},
            citations=[],
            citation_state="no_citations",
            outcome="insufficient_evidence",
        ),
    )
    return r | {"dataset_sha256": ds.sha256_text(Path(data).read_text(encoding="utf-8"))} | extra


class History:
    def __init__(self, versions=(), commits=None):
        self.versions, self.commits = dict(versions), commits or {}

    def by_sha256(self, digest):
        return self.versions.get(digest)

    def at_commit(self, commit):
        return self.commits.get(commit)


def test_references_must_be_the_ones_the_report_was_graded_with(tmp_path):
    data = dataset_file(tmp_path)
    report = report_for(tmp_path, data)
    same = ds.resolve_references(report, data)
    assert (same["status"], sorted(same["references"]), same["excluded"]) == ("original", ["q1", "q2"], [])
    original_text = data.read_text(encoding="utf-8")
    changed = dataset_file(tmp_path, q1={"expected_answer": "EUR 900"})  # a changed expected answer
    with pytest.raises(ds.ReferenceMismatch, match="changed since this report was graded"):
        ds.resolve_references(report, changed)
    regraded = ds.resolve_references(report, changed, regrade=True)
    assert regraded["status"] == "regraded" and regraded["references"]["q1"]["expected_answer"] == "EUR 900"
    from_git = ds.resolve_references(
        report, changed, history=History({report["dataset_sha256"]: ("c0ffee", original_text)})
    )
    assert (from_git["status"], from_git["version"]) == ("original_from_git", "c0ffee")
    assert from_git["references"]["q1"]["expected_answer"] == "EUR 800"


def test_question_identity_is_checked_not_just_the_id(tmp_path):
    data = dataset_file(tmp_path, q1={"question": "What was paid?"})  # the id q1 now means another question
    report = report_for(tmp_path, data)
    report["questions"].append(entry("q9"))
    out = ds.resolve_references(report, data)
    assert out["excluded"] == [
        {"id": "q1", "reason": "question id reused for a different question"},
        {"id": "q9", "reason": "unknown question id in the reference version"},
    ]
    assert list(out["references"]) == ["q2"]
    graded = analysis.analyze_report(report, out, "r", report_name="r.json")
    assert graded["metrics"]["questions"] == 1 and graded["usage"]["logical_invocations"] == 3


def test_reports_without_a_dataset_fingerprint(tmp_path):
    data = dataset_file(tmp_path)
    old = report_for(tmp_path, data)
    del old["dataset_sha256"]
    assert ds.resolve_references(old, data)["status"] == "unverifiable"
    via = ds.resolve_references(
        old | {"git_commit": "d2c6dca"}, data, history=History(commits={"d2c6dca": data.read_text(encoding="utf-8")})
    )
    assert (via["status"], via["version"]) == ("original_via_recorded_commit", "d2c6dca")
    dirty = ds.resolve_references(old | {"git_commit": "d2c6dca-dirty"}, data, history=History())
    assert dirty["status"] == "unverifiable"  # a dirty tree's dataset is not the committed one
    manifest_only = old | {"manifest": {"recorded": {"dataset": {"sha256": "f" * 64}}}}
    with pytest.raises(ds.ReferenceMismatch):
        ds.resolve_references(manifest_only, data)


def test_a_dataset_repeating_an_id_is_refused(tmp_path):
    data = tmp_path / "dup.json"
    q = {
        "id": "q1",
        "scenario": "s",
        "category": "c",
        "question": "What is due?",
        "acceptable_statuses": [],
        "expected_answer": "",
        "expected_sources": [],
    }
    data.write_text(json.dumps({"questions": [q, q]}), encoding="utf-8")
    with pytest.raises(ds.ReferenceMismatch, match="repeats a question id"):
        ds.resolve_references(report_for(tmp_path, data), data)


def test_git_history_reads_committed_versions(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    (repo / "evaluation").mkdir(parents=True)
    path = repo / "evaluation" / "q.json"
    path.write_text("now", encoding="utf-8")
    calls = []

    def fake_run(args, **kw):
        calls.append(args[3:])
        out = {"log": "c2\nc1\n", "show": "old" if args[-1].startswith("c1") else "now"}[args[3]]
        return SimpleNamespace(stdout=out)

    monkeypatch.setattr(ds.subprocess, "run", fake_run)
    history = ds.GitHistory(path, repo)
    assert history.by_sha256(ds.sha256_text("old")) == ("c1", "old") and history.by_sha256("none") is None
    assert history.at_commit("c2") == "now" and calls[0] == ["log", "--format=%H", "--", "evaluation/q.json"]
    outside = ds.GitHistory(tmp_path / "elsewhere.json", repo)
    assert outside.at_commit("c1") is None and outside.by_sha256("x") is None

    def fail(*a, **k):
        raise subprocess.SubprocessError("no git")

    monkeypatch.setattr(ds.subprocess, "run", fail)
    assert history.at_commit("c1") is None


def test_cli_analyze_refuses_changed_references_unless_regrading(tmp_path, dataset, stubbed, capsys):  # noqa: F811
    _, path = run(tmp_path, dataset, RunConfig(), ExtractiveMockClient)
    changed = tmp_path / "changed.json"
    text = json.loads(dataset.read_text(encoding="utf-8"))
    text["questions"][0]["expected_answer"] = "changed"
    changed.write_text(json.dumps(text), encoding="utf-8")
    assert cli.main(["analyze", str(path), "--dataset", str(changed)]) == 2
    assert "changed since this report was graded" in capsys.readouterr().err
    assert cli.main(["analyze", str(path), "--dataset", str(changed), "--regrade"]) == 0
    assert "references regraded" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ F4


def fingerprinted(kind, report, report_sha=None, evaluator=None, **labels):
    cands = report_candidates(report)
    return AnnotationSet(
        report="r.json",
        run_label="run",
        source="test",
        report_sha256=report_sha,
        evaluator={"type": kind, "id": evaluator or kind},
        annotations=[ann(q, labels.get(q, "correct")).model_copy(update={"candidate_sha256": cands[q]}) for q in cands],
    )


def test_duplicate_annotations_are_rejected():
    with pytest.raises(ValueError, match="duplicate annotations for question ids: q1"):
        aset("human", ann("q1"), ann("q1"))


def test_identity_of_annotations_against_the_report(tmp_path):
    report = saved_report(entry(), entry("q2"))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    sha = report_fingerprint(path)
    cands = report_candidates(report)
    good = fingerprinted("llm_judge", report, sha)
    assert check_identity(good, cands, sha)["status"] == "verified"
    old = aset("assistant_review", ann("q1"), ann("q7"))  # an older transcription: no fingerprints
    ident = check_identity(old, cands, sha)
    assert (ident["status"], ident["unknown_question_ids"]) == ("partially_verifiable", ["q7"])
    other_report = check_identity(good, cands, "0" * 64)
    assert other_report["status"] == "incompatible" and "report fingerprint differs" in other_report["problems"][0]
    changed = copy.deepcopy(report)
    changed["questions"][0]["result"]["answer"]["answer"] = "EUR 9"
    assert check_identity(good, report_candidates(changed))["problems"] == ["q1: candidate fingerprint differs"]
    assert summarize(old, ["q1"])["excluded_unknown_ids"] == 1 and summarize(old, ["q1"])["annotated"] == 1
    assert candidate_fingerprint("q1", "Q", None) != candidate_fingerprint("q1", "Q", {"answer": ""})


def test_agreement_refuses_annotations_of_different_candidates(tmp_path):
    report = saved_report(entry(), entry("q2"))
    judge = fingerprinted("llm_judge", report, "a" * 64)
    claude = fingerprinted("assistant_review", report, "a" * 64, "claude-code")
    a = agreement(claude, judge, question_ids=["q1", "q2"])
    assert (a["identity"], a["pairs"]) == ("verified", 2)
    assert agreement(aset("assistant_review", ann("q1"), report="r.json"), judge)["identity"] == "partially_verifiable"
    with pytest.raises(ValueError, match="different reports"):
        agreement(aset("human", ann("q1"), report="other.json"), judge)
    with pytest.raises(ValueError, match="report fingerprints differ"):
        agreement(fingerprinted("human", report, "b" * 64), judge)
    changed = copy.deepcopy(report)
    changed["questions"][0]["result"]["answer"]["answer"] = "EUR 9"
    with pytest.raises(ValueError, match="q1: the two sets grade different candidate answers"):
        agreement(fingerprinted("human", changed, "a" * 64), judge)
    unknown = agreement(
        aset("human", ann("q1"), ann("zz")), aset("llm_judge", ann("q1"), ann("zz")), question_ids=["q1"]
    )
    assert unknown["shared_questions"] == 1


def test_analysis_keeps_assistant_evaluators_apart_and_drops_contradicting_sets(tmp_path):
    report = saved_report(entry(), entry("q2"))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    claude = aset("assistant_review", ann("q1"), ann("q2", "incorrect"))
    claude.evaluator.id = "claude-code"
    chatgpt = aset("assistant_review", ann("q1"), ann("q2", "partially_correct"))
    chatgpt.evaluator.id = "chatgpt"
    stale = fingerprinted("llm_judge", report, "0" * 64)
    refs = {
        "status": "original",
        "references": {
            "q1": {"acceptable_statuses": ["answered"], "expected_sources": []},
            "q2": {"acceptable_statuses": ["answered"], "expected_sources": []},
        },
        "excluded": [],
    }
    out = analysis.analyze_report(report, refs, "r", [claude, chatgpt, stale], "r.json", report_fingerprint(path))
    ((_, rows),) = out["annotations"].items()
    assert [(s["evaluator"]["id"], s["correct"]["n"], s["identity"]) for s in rows] == [
        ("claude-code", 1, "partially_verifiable"),
        ("chatgpt", 1, "partially_verifiable"),
    ]
    assert out["rejected_annotations"][0]["evaluator"]["type"] == "llm_judge"


# ------------------------------------------------------------------------------------------------ F5


class Broken(SpanExporter):
    def export(self, spans):
        raise OSError("disk full")

    def shutdown(self):
        pass


@pytest.mark.parametrize(
    "config, factory",
    [
        (RunConfig(generation="live", max_calls=6), NoRetries),
        (RunConfig(pipeline="agentic", generation="live", max_calls=12), agentic.AgenticMockClient),
        (RunConfig(pipeline="langgraph", generation="live", max_calls=12), agentic.AgenticMockClient),
    ],
)
def test_replay_spans_claim_no_provider_request_and_no_new_usage(tmp_path, dataset, stubbed, config, factory):  # noqa: F811
    report, _ = run(tmp_path, dataset, config, factory)
    plain = replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        traced = replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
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
        assert replay_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())["counts"] == plain["counts"]
    finally:
        telemetry.shutdown()


def test_parity_spans_are_replays_too(tmp_path, dataset, stubbed):  # noqa: F811
    report, _ = run(tmp_path, dataset, RunConfig(pipeline="agentic"), agentic.AgenticMockClient)
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    try:
        out = evaluation.parity_report(report, "qdrant", EMBEDDER, RERANKER, SCENARIOS, Settings())
    finally:
        telemetry.shutdown()
    assert out["counts"]["behavioural_parity"] == 2
    names = {s.name for s in exporter.get_finished_spans()}
    assert "replay chat claude-haiku-5-5" in names or any(n.startswith("replay chat ") for n in names)
    assert not any(n.startswith("chat ") for n in names)
    assert telemetry.replay_generation() is None  # the replay marker does not leak out


# ------------------------------------------------------------------------------------------------ F6


def judge(script, answer=None):
    return judge_answer(ScriptedClient(script), "q", "Q?", answer, [], "ref")


def test_the_judge_accepts_only_one_complete_verdict_call():
    truncated = judge([verdict() | {"stop_reason": "max_tokens"}])
    assert (truncated.status, truncated.error) == ("invalid_response", "truncated response (stop_reason max_tokens)")
    assert truncated.usage == {"input_tokens": 1200, "output_tokens": 80}  # usage kept for an invalid response
    extra = verdict()
    extra["content"] = extra["content"] * 2
    assert judge([extra]).error == "expected exactly one submit_verdict call, got ['submit_verdict', 'submit_verdict']"
    other = verdict()
    other["content"] = other["content"] + [{"type": "tool_use", "id": "k", "name": "search", "input": {}}]
    assert judge([other]).status == "invalid_response"
    negative = judge([CASES["wrong"]], {"status": "answered", "answer": "x"})
    assert (negative.status, negative.verdict.correctness, negative.candidate_status) == (
        "verdict",
        "incorrect",
        "answered",
    )  # a valid negative verdict is a verdict, not a failure
    no_usage = judge_answer(
        SimpleNamespace(create=lambda **r: SimpleNamespace(stop_reason="end_turn", content=[], usage=None)),
        "q",
        "Q?",
        None,
        [],
        None,
    )
    assert (no_usage.status, no_usage.usage) == ("invalid_response", None)


def test_judge_summary_and_annotations_carry_statuses_and_fingerprints():
    report = {"questions": [entry("a"), entry("c", answer={"status": "conflicting_evidence", "answer": "Conflict."})]}
    results = judge_report(report, {}, ScriptedClient([CASES["correct"], verdict(abstention="appropriate")]))
    summary = judge_summary(results)
    assert summary["verdicts_by_candidate_status"] == {"answered": 1, "conflicting_evidence": 1}
    assert summary["input_tokens"] == 2400 and summary["responses_with_usage"] == 2
    judged = as_annotation_set(results, "r.json", "run", "scripted", report_sha256="a" * 64)
    assert judged.report_sha256 == "a" * 64
    assert [a.candidate_sha256 for a in judged.annotations] == list(report_candidates(report).values())


def test_the_rubric_separates_correctness_grounding_and_conflict():
    assert "an answer can be correct yet unsupported by its evidence" in JUDGE_SYSTEM_PROMPT
    assert "grounding in the supplied evidence excerpts only" in JUDGE_SYSTEM_PROMPT
    assert "missing information is not a conflict" in JUDGE_SYSTEM_PROMPT


# ------------------------------------------------------------------------------------------------ F7


def test_a_human_approval_is_a_workflow_decision_not_a_grade(tmp_path):
    decision = WorkflowDecision(
        report="r.json",
        question_id="turn-3",
        decision="approve",
        submitted_by="project owner",
        basis="assistant review (chatgpt) forwarded by the user",
        reason="supported by the invoice",
    )
    folder = tmp_path / "decisions"
    folder.mkdir()
    (folder / "d.json").write_text(decision.model_dump_json(), encoding="utf-8")
    assert load_decision_dir(folder) == [decision] and load_decision_dir(tmp_path / "none") == []
    with pytest.raises(ValueError):
        WorkflowDecision.model_validate(decision.model_dump() | {"correctness": "correct"})
