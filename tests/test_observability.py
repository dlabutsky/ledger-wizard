"""Integration: local OpenTelemetry traces of the real offline flows (scenario files, Qdrant local mode, fake vectors,
scripted and stand-in models). The span trees must mirror the execution path, and nothing may leave the machine."""

import socket

import anthropic
import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient

from ledger_wizard import observability, telemetry

pytestmark = pytest.mark.integration


@pytest.fixture
def offline(monkeypatch):
    attempts = []
    real = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "localhost", "::1"):
            attempts.append(host)
            raise OSError("network disabled in this test")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **k: pytest.fail("no API client"))
    return attempts


def test_demo_traces_mirror_every_execution_path(tmp_path, offline):
    client = QdrantClient(":memory:")
    try:
        summary = observability.run_demo(tmp_path, client, FakeEmbedder(dim=1024))
    finally:
        client.close()
    assert offline == [] and not telemetry.enabled()
    spans = telemetry.load_spans(summary["spans_file"])
    assert [t["name"] for t in summary["traces"]] == [
        "invoke_agent accounting",
        "invoke_workflow standard_rag",
        "invoke_agent agentic_rag",
        "invoke_agent langgraph_rag",
        "invoke_workflow conversation_turn",
        "human_review decision",
    ]
    assert summary["outcomes"] == {
        "accounting": "complete",
        "standard": "answered",
        "agentic": "answered",
        "langgraph": "answered",
        "langgraph_mcp": None,
        "turn": "paused",
        "decision": "approved",
    }
    by_trace = {t["name"]: observability.span_rows(spans, t["trace_id"]) for t in summary["traces"]}
    accounting = [r["name"] for r in by_trace["invoke_agent accounting"]]
    assert accounting[0] == "invoke_agent accounting" and accounting.count("execute_tool submit_proposal") == 1
    root = by_trace["invoke_agent accounting"][0]["attributes"]
    assert root["gen_ai.usage.input_tokens"] > 0 and root["ledgerwizard.model_calls"] == accounting.count(
        "chat scripted-mock"
    )
    agentic = by_trace["invoke_agent agentic_rag"]
    searches = [r for r in agentic if r["name"] == "execute_tool search_documents"]
    assert searches and all(r["depth"] == 1 for r in searches)
    assert {r["name"] for r in agentic if r["depth"] == 2} == {"retrieval"}  # retrieval nests under its tool call
    assert agentic[0]["attributes"]["ledgerwizard.searches"] == len(searches)
    (phase,) = summary["review_phases"]
    assert phase["linked_to_turn"] and phase["status"] == "approved" and phase["human_waiting_ms"] >= 0
    for s in spans:  # no prompts, questions or document text in default telemetry
        assert "SI-0042" not in str(s["attributes"]) and "Contoso" not in str(s["attributes"])
