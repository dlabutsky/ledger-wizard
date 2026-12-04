"""Unit tests: local OpenTelemetry instrumentation (in-memory exporter) and the observability helpers.

Every pipeline runs through its existing unit fixtures (scripted models, stubbed retrieval) with tracing switched
on, and the spans must mirror the real execution path: hierarchy, counters, usage and errors. Telemetry must not
change results, must not carry content, and an exporter failure must not break an operation.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import good_proposal_dict, make_context
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_unit_agentic import INV, QUESTION, Model, answer, index, search  # noqa: F401
from test_unit_agentic import run as agentic_run
from test_unit_langgraph import graph
from test_unit_mcp import CONFIG, DOCS, env  # noqa: F401
from test_unit_rag import SCENARIO, message, retrieval  # noqa: F401
from test_unit_rag import ask as rag_ask
from test_unit_workflow import scenario, submit_script, trace_dir  # noqa: F401

from ledger_wizard import observability, telemetry, workflow
from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.config import Settings
from ledger_wizard.mcp_retrieval.client import McpRetrieval
from ledger_wizard.rag import conversation as cv

pytestmark = pytest.mark.unit


@pytest.fixture
def spans():
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    yield lambda: [telemetry.span_record(s) for s in exporter.get_finished_spans()]
    telemetry.shutdown()


def names(records, parent=None):
    """Child span names of ``parent`` (a record) in start order; roots when None."""
    pid = parent["span_id"] if parent else None
    return [r["name"] for r in sorted((r for r in records if r["parent_id"] == pid), key=lambda r: r["start_ns"])]


def find(records, name):
    return [r for r in records if r["name"] == name]


def test_tracing_is_a_no_op_until_configured():
    telemetry.shutdown()
    assert not telemetry.enabled() and telemetry.current_ids() is None
    client = ScriptedClient([])
    assert telemetry.traced_client(client, "live") is client
    with telemetry.span("x", gen_ai__operation__name="chat") as s:
        assert not s.is_recording()
    assert telemetry.instrument("y")(lambda v: v + 1)(1) == 2
    assert telemetry.link(None) == []


def test_accounting_run_and_replay(spans, trace_dir):  # noqa: F811
    live = workflow.run_scenario(
        "unit",
        Settings(mode="live"),
        client=ScriptedClient(submit_script(good_proposal_dict()), model="claude-haiku-5-5"),
    )
    workflow.replay_trace(Path(live.trace_path))
    records = spans()
    run, replay = find(records, "invoke_agent accounting")
    assert names(records, run) == ["chat claude-haiku-5-5", "execute_tool submit_proposal", "validate accounting"]
    a = run["attributes"]
    assert (a["gen_ai.operation.name"], a["ledgerwizard.mode"], a["ledgerwizard.ledger_status"]) == (
        "invoke_agent",
        "live",
        "complete",
    )
    assert (a["gen_ai.usage.input_tokens"], a["ledgerwizard.model_calls"], run["status"]) == (900, 1, "unset")
    chat = find(records, "chat claude-haiku-5-5")[0]["attributes"]
    assert (chat["gen_ai.provider.name"], chat["gen_ai.usage.output_tokens"]) == ("anthropic", 300)
    r = replay["attributes"]
    assert (r["ledgerwizard.replay_status"], r["ledgerwizard.execution"], r["ledgerwizard.recorded_generation"]) == (
        "exact",
        "replay",
        "live",
    )
    # a replay claims no provider request and no newly incurred usage (13.1 F5)
    assert r["ledgerwizard.recorded_usage.input_tokens"] == 900 and "gen_ai.usage.input_tokens" not in r
    (replayed,) = find(records, "replay chat claude-haiku-5-5")
    assert replayed["kind"] == "internal" and "gen_ai.operation.name" not in replayed["attributes"]
    assert replayed["attributes"]["ledgerwizard.recorded_usage.output_tokens"] == 300
    assert not any(k.startswith("gen_ai.usage") for k in replayed["attributes"])
    assert replayed["attributes"]["gen_ai.provider.name"] == "ledgerwizard.replay"
    assert names(records, replay) == [
        "replay chat claude-haiku-5-5",
        "execute_tool submit_proposal",
        "validate accounting",
    ]


def test_a_failed_accounting_run_is_an_error_span(spans, trace_dir):  # noqa: F811
    workflow.run_scenario("unit", Settings(mode="mock"), client=ScriptedClient([]))  # script exhausted: api_error
    (run,) = find(spans(), "invoke_agent accounting")
    assert (run["status"], run["attributes"]["error.type"]) == ("error", "api_error")


def test_standard_rag_spans_and_no_content(spans, retrieval):  # noqa: F811
    retrieval.hits = [INV]
    r = rag_ask(reranker="RERANKER")
    records = spans()
    (root,) = find(records, "invoke_workflow standard_rag")
    assert names(records, root) == ["retrieval", "chat extractive-mock", "validate answer"]
    assert (root["attributes"]["ledgerwizard.outcome"], root["attributes"]["ledgerwizard.citation_state"]) == (
        r.outcome,
        r.citation_state,
    )
    assert find(records, "retrieval")[0]["attributes"]["ledgerwizard.retrieval.hits"] == 1
    flat = json.dumps(records)
    assert "NW-118" not in flat and "Total due" not in flat  # no question or document text in telemetry


def test_standard_rag_failure_is_marked(spans, retrieval):  # noqa: F811
    retrieval.hits = [INV]
    rag_ask(generation="live", model_client=ScriptedClient([]))
    (root,) = find(spans(), "invoke_workflow standard_rag")
    assert root["attributes"]["error.type"] == "generation_failed"
    assert find(spans(), "chat scripted-mock")[0]["attributes"]["error.type"] == "RuntimeError"


def test_agentic_spans_follow_the_tool_path(spans, index):  # noqa: F811
    index.results = {"NW-118 due": [INV]}
    agentic_run(
        Model(message(search("NW-118 due")), message(answer(cites=[(INV.hit.chunk_id, "Total due: EUR 800.00")])))
    )
    records = spans()
    (root,) = find(records, "invoke_agent agentic_rag")
    assert names(records, root) == [
        "chat fake-model",
        "execute_tool search_documents",
        "chat fake-model",
        "execute_tool submit_answer",
        "validate answer",
    ]
    (tool,) = find(records, "execute_tool search_documents")
    assert names(records, tool) == ["retrieval"] and tool["attributes"]["ledgerwizard.search.status"] == "retrieved"
    assert root["attributes"]["ledgerwizard.searches"] == 1 and "error.type" not in root["attributes"]
    agentic_run(Model(RuntimeError("down")))
    failed = find(spans(), "invoke_agent agentic_rag")[-1]
    assert failed["attributes"]["error.type"] == "api_error"


def test_langgraph_spans_include_graph_model_calls(spans, index):  # noqa: F811
    index.results = {"NW-118 due": [INV]}
    graph(Model(message(search("NW-118 due")), message(answer(cites=[(INV.hit.chunk_id, "Total due: EUR 800.00")]))))
    records = spans()
    (root,) = find(records, "invoke_agent langgraph_rag")
    children = names(records, root)
    assert (
        children[:2] == ["chat fake-model", "execute_tool search_documents"] and children.count("chat fake-model") == 2
    )
    chat = find(records, "chat fake-model")[0]["attributes"]
    assert (chat["gen_ai.provider.name"], chat["gen_ai.usage.input_tokens"]) == ("anthropic", 1200)
    graph(Model(RuntimeError("down")))
    assert find(spans(), "invoke_agent langgraph_rag")[-1]["attributes"]["error.type"] == "api_error"


def test_conversation_turn_and_linked_review_decision(spans, index):  # noqa: F811
    index.results = {"NW-118 due": [INV]}
    sc = SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context())
    saver, tid = InMemorySaver(serde=cv.strict_serde()), cv.new_thread_id()
    paused = cv.ask_in_thread(
        saver,
        tid,
        "q",
        "e",
        sc,
        QUESTION,
        cv.ThreadConfig(),
        new=True,
        review=True,
        settings=Settings(),
        model_client=Model(
            message(search("NW-118 due")), message(answer(cites=[(INV.hit.chunk_id, "Total due: EUR 800.00")]))
        ),
    )
    cv.decide_review(
        saver,
        tid,
        sc,
        {"thread_id": tid, "turn": 1, "review_id": paused.review["review_id"], "decision": "approve"},
        checkpoint_id=paused.checkpoint_id,
        settings=Settings(),
    )
    records = spans()
    (turn,) = find(records, "invoke_workflow conversation_turn")
    (decision,) = find(records, "human_review decision")
    assert turn["attributes"]["gen_ai.conversation.id"] == tid == decision["attributes"]["gen_ai.conversation.id"]
    assert turn["attributes"]["ledgerwizard.turn_status"] == "paused" and decision["trace_id"] != turn["trace_id"]
    assert decision["links"] and decision["links"][0]["trace_id"] == turn["trace_id"]  # correlated, not nested
    a = decision["attributes"]
    assert a["ledgerwizard.review.decision"] == "approve" and a["ledgerwizard.review.waiting_ms"] >= 0
    assert a["ledgerwizard.original.total_ms"] == paused.result.timings_ms["total"]
    failed = cv.ask_in_thread(
        saver,
        tid,
        "q",
        "e",
        sc,
        "Next?",
        cv.ThreadConfig(),
        checkpoint_id=cv.thread_info(saver, tid).checkpoint_id,
        settings=Settings(),
        model_client=Model(RuntimeError("down")),
    )
    assert failed.status == "failed"
    assert find(spans(), "invoke_workflow conversation_turn")[-1]["attributes"]["error.type"] == "turn_failed"


def test_mcp_retrieval_is_a_host_side_client_span(spans, env):  # noqa: F811
    with McpRetrieval(env.server, SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS), CONFIG) as b:
        b.search("total due", None)
    (r,) = find(spans(), "retrieval")
    assert (r["kind"], r["attributes"]["ledgerwizard.retrieval.transport"]) == ("client", "mcp (stdio)")
    assert r["attributes"]["ledgerwizard.timing_scope"] == "host_side_round_trip"


def test_exceptions_are_recorded_and_propagate_unchanged(spans):
    with pytest.raises(KeyError):
        with telemetry.span("work"):
            raise KeyError("x")
    with telemetry.span("handled") as s:
        telemetry.mark_error(s, "limit_reached")
        assert telemetry.current_ids()["span_id"]
    work, handled = spans()
    assert (work["attributes"]["error.type"], work["status"]) == ("KeyError", "error")
    assert handled["attributes"]["error.type"] == "limit_reached"
    telemetry.set_attributes(telemetry.current_span(), ignored=None)


class Broken(SpanExporter):
    def export(self, spans):
        raise OSError("disk full")

    def shutdown(self):
        pass


def test_an_exporter_failure_never_changes_a_result(retrieval):  # noqa: F811
    retrieval.hits = [INV]
    telemetry.configure(Broken())
    try:
        r = rag_ask()
    finally:
        telemetry.shutdown()
    assert r.outcome == "answered"  # the business result is unaffected


def test_spans_are_saved_locally_and_loaded(tmp_path):
    path = tmp_path / "s" / "spans.jsonl"
    telemetry.configure(telemetry.JsonlSpanExporter(path))
    try:
        with telemetry.span("root", n=[1, 2], obj=Path("x")):
            with telemetry.span("child", "client"):
                pass
    finally:
        telemetry.shutdown()
    child, root = telemetry.load_spans(path)
    assert child["parent_id"] == root["span_id"] and child["kind"] == "client"
    assert root["attributes"] == {"n": ["1", "2"], "obj": "x"} and root["duration_ms"] >= 0
    assert telemetry.load_spans(tmp_path / "missing.jsonl") == [] and telemetry.now_iso().endswith("Z")


def test_the_traced_client_keeps_its_wrapping_idempotent(spans):
    inner = ScriptedClient([{"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"}])
    traced = telemetry.traced_client(inner, "mock")
    assert telemetry.traced_client(traced, "mock") is traced and traced.model == "scripted-mock"
    traced.create(system="s", messages=[], tools=[])
    assert find(spans(), "chat scripted-mock")[0]["attributes"]["gen_ai.provider.name"] == "ledgerwizard.mock"


# ------------------------------------------------------------------------------------------ observability


def sample_spans(index):  # noqa: F811
    index.results = {"NW-118 due": [INV]}
    exporter = InMemorySpanExporter()
    telemetry.configure(exporter)
    sc = SimpleNamespace(name="s1", documents=SCENARIO.documents, context=make_context())
    saver, tid = InMemorySaver(serde=cv.strict_serde()), cv.new_thread_id()
    try:
        paused = cv.ask_in_thread(
            saver,
            tid,
            "q",
            "e",
            sc,
            QUESTION,
            cv.ThreadConfig(),
            new=True,
            review=True,
            settings=Settings(),
            model_client=Model(
                message(search("NW-118 due")), message(answer(cites=[(INV.hit.chunk_id, "Total due: EUR 800.00")]))
            ),
        )
        cv.decide_review(
            saver,
            tid,
            sc,
            {"thread_id": tid, "turn": 1, "review_id": paused.review["review_id"], "decision": "reject"},
            checkpoint_id=paused.checkpoint_id,
            settings=Settings(),
        )
    finally:
        telemetry.shutdown()
    return [telemetry.span_record(s) for s in exporter.get_finished_spans()]


def test_span_rows_traces_and_review_phases(index):  # noqa: F811
    records = sample_spans(index)
    found = observability.traces(records)
    assert [t["name"] for t in found] == ["invoke_workflow conversation_turn", "human_review decision"]
    rows = observability.span_rows(records, found[0]["trace_id"])
    assert (
        rows[0]["depth"] == 0
        and rows[0]["start_ms"] == 0.0
        and {r["name"] for r in rows if r["depth"] == 2} == {"retrieval"}
    )
    assert observability.span_rows(records, "0" * 32) == []
    (phase,) = observability.review_phases(records)
    assert (phase["decision"], phase["linked_to_turn"], phase["status"]) == ("reject", True, "rejected")
    assert phase["human_waiting_ms"] >= 0 and phase["review_execution_ms"] > 0
    orphan = dict(records[0]) | {"parent_id": "f" * 16, "trace_id": "e" * 32}  # parent not in the file
    assert observability.span_rows([orphan], "e" * 32)[0]["depth"] == 0


def test_run_demo_wires_every_flow(monkeypatch, tmp_path):
    import ledger_wizard.ingestion as ingestion
    import ledger_wizard.mcp_retrieval.client as mcp_client
    import ledger_wizard.rag.agentic as agentic
    import ledger_wizard.rag.langgraph_agentic as lg
    import ledger_wizard.rag.pipeline as pipeline
    import ledger_wizard.retrieval.store as store

    calls = []
    done = SimpleNamespace(outcome="answered", ledger_status="complete")
    monkeypatch.setattr(ingestion, "load_scenario", lambda name: SimpleNamespace(name=name))
    monkeypatch.setattr(store, "index_scenario", lambda *a, **k: calls.append("index"))
    monkeypatch.setattr(workflow, "run_scenario", lambda *a, **k: calls.append("accounting") or done)
    monkeypatch.setattr(pipeline, "ask", lambda *a, **k: calls.append("standard") or done)
    monkeypatch.setattr(agentic, "ask_agentic", lambda *a, **k: calls.append("agentic") or done)
    monkeypatch.setattr(
        lg, "ask_langgraph", lambda *a, **k: calls.append(("langgraph", "retrieval_backend" in k)) or done
    )

    class FakeMcp:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return "backend"

        def __exit__(self, *exc):
            calls.append("mcp closed")

    monkeypatch.setattr(mcp_client, "McpRetrieval", FakeMcp)
    monkeypatch.setattr(mcp_client, "server_parameters", lambda *a, **k: "params")
    paused = SimpleNamespace(turn=1, review={"review_id": "r"}, checkpoint_id="c", status="paused")
    monkeypatch.setattr(cv, "ask_in_thread", lambda *a, **k: calls.append("turn") or paused)
    monkeypatch.setattr(
        cv, "decide_review", lambda *a, **k: calls.append("decide") or SimpleNamespace(status="approved")
    )
    summary = observability.run_demo(tmp_path, "client", "embedder", SimpleNamespace(model_name="R"), mcp=True)
    assert calls == [
        "index",
        "accounting",
        "standard",
        "agentic",
        ("langgraph", False),
        ("langgraph", True),
        "mcp closed",
        "turn",
        "decide",
    ]
    assert summary["outcomes"]["langgraph_mcp"] == "answered" and summary["spans"] == 0
    assert not telemetry.enabled()  # the demo always switches tracing off again
    no_mcp = observability.run_demo(tmp_path, "client", "embedder")
    assert no_mcp["outcomes"]["langgraph_mcp"] is None


def test_cli_demo_and_show(monkeypatch, tmp_path, capsys, index):  # noqa: F811
    import ledger_wizard.retrieval.cli as rcli

    closed = []
    monkeypatch.setattr(rcli, "connect_memory", lambda: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(rcli, "load_embedder", lambda: "E")
    monkeypatch.setattr(rcli, "load_reranker", lambda: "R")
    monkeypatch.setattr(
        observability,
        "run_demo",
        lambda out, client, emb, rer, mcp: {
            "spans_file": str(out),
            "spans": 2,
            "traces": [{"name": "t", "spans": 2, "duration_ms": 1.0, "status": "unset"}],
            "review_phases": [],
            "outcomes": {"mcp": mcp},
        },
    )
    assert observability.main(["demo", "--out", str(tmp_path), "--no-mcp"]) == 0 and closed == [True]
    assert '"mcp": false' in capsys.readouterr().out
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "t"))
    assert observability.default_dir() == tmp_path / "t"
    path = tmp_path / "spans.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in sample_spans(index)), encoding="utf-8")
    error = json.loads(path.read_text(encoding="utf-8").splitlines()[0]) | {"attributes": {"error.type": "X"}}
    path.write_text(
        path.read_text(encoding="utf-8") + "\n" + json.dumps(error | {"span_id": "a" * 16}), encoding="utf-8"
    )
    assert observability.main(["show", str(path)]) == 0
    out = capsys.readouterr().out
    assert "invoke_workflow conversation_turn" in out and "human_review decision" in out and "error=X" in out


def test_a_candidate_without_a_recorded_time_reports_no_waiting_time(spans):
    with telemetry.span("human_review decision"):
        cv._trace_review({}, "reject")  # e.g. a candidate recorded before 12.1: unknown, never estimated
    (decision,) = spans()
    assert decision["attributes"] == {"ledgerwizard.review.decision": "reject"} and decision["links"] == []
