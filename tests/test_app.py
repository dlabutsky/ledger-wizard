"""Headless smoke test of the Streamlit UI in mock mode (no browser, no API, no Qdrant server).

The Semantic Search tab gets a Qdrant local-mode client instead of a server connection.
"""

from pathlib import Path

import pytest
import streamlit as st
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

from ledger_wizard.retrieval import cli

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline_qdrant(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_MODE", "mock")
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))  # never the user's real traces
    monkeypatch.setattr(cli, "connect", lambda: QdrantClient(":memory:"))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.mark.parametrize(
    "index, element, status",
    [(0, "success", "COMPLETE"), (1, "success", "COMPLETE"), (2, "warning", "PARTIAL"),
     (3, "success", "COMPLETE")],  # 3 = first FinBalance import
)
def test_scenario_runs_in_ui(index, element, status):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "MOCK MODE" in at.info[0].value
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[index]).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    banners = [e.value for e in getattr(at, element) if "ledger status:" in e.value]
    assert len(banners) == 1 and f"ledger status: {status} —" in banners[0]  # exact status, not a substring
    every = " ".join(e.value for e in [*at.success, *at.warning, *at.error])
    assert "INCOMPLETE" not in every and "UNAVAILABLE" not in every


BAD_SUBMIT = {"type": "tool_use", "id": "t", "name": "submit_proposal", "input": {"entries": [{
    "entry_id": "E1", "date": "2026-03-03", "description": "x", "event_type": "supplier_invoice",
    "document_ref": "NW-118", "lines": [{"account": "9999", "side": "debit", "amount": "800.00"},
                                        {"account": "2000", "side": "credit", "amount": "800.00", "counterparty": "N"}],
    "evidence": [{"doc_id": "D001", "quote": "Total due: EUR 800.00"}]}]}}
GIVE_UP = {"content": [{"type": "text", "text": "giving up"}], "stop_reason": "end_turn"}


@pytest.mark.parametrize("script, status", [
    ([{"content": [BAD_SUBMIT]}] * 3, "INCOMPLETE"),  # retry limit: proposal kept, run unsuccessful
    ([GIVE_UP, GIVE_UP], "UNAVAILABLE"),  # no proposal at all
])
def test_ui_shows_unsuccessful_runs_as_errors_never_complete(monkeypatch, script, status):
    """Regression (F4): 'COMPLETE' is a substring of 'INCOMPLETE'; assert the exact banner and its type."""
    from ledger_wizard import workflow
    from ledger_wizard.agent.llm import ScriptedClient

    monkeypatch.setattr(workflow, "make_client", lambda name, settings: ScriptedClient(list(script)))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert any(f"ledger status: {status} —" in e.value for e in at.error)
    assert not any("ledger status:" in e.value for e in [*at.success, *at.warning])


def test_recorded_trace_can_be_replayed_in_ui(tmp_path):
    from ledger_wizard.agent.llm import ScriptedClient
    from ledger_wizard.config import Settings
    from ledger_wizard.ingestion import SCENARIOS_DIR
    from ledger_wizard.workflow import run_scenario

    script = ScriptedClient.from_file(SCENARIOS_DIR / "a_normal" / "mock_run.json")
    run_scenario("a_normal", Settings(mode="live"), client=script)  # records a trace into tmp_path
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    (box,) = [s for s in at.sidebar.selectbox if s.label == "Recorded trace"]
    assert box.value.parent == tmp_path
    replay_button = [b for b in at.sidebar.button if "Replay trace" in b.label][0]
    replay_button.click().run()
    assert not at.exception
    assert any("**REPLAY** of" in i.value for i in at.info)
    assert any("**Exact reproduction**" in s.value for s in at.success)
    assert any("ledger status: COMPLETE —" in s.value for s in at.success)


def test_rag_tab_asks_for_indexing_first_without_calling_anything(monkeypatch):
    import anthropic

    def no_api(*a, **k):
        raise AssertionError("no API client may be created when the app renders")

    monkeypatch.setattr(anthropic, "Anthropic", no_api)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Index it in the 🔎 Semantic search tab first" in w.value for w in at.warning)


def test_semantic_search_tab_renders_without_server_or_model():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert [t.label for t in at.tabs][-2:] == ["🔎 Semantic search", "💬 Ask documents (RAG)"]
    assert any("is not indexed yet" in w.value for w in at.warning)
    assert any("**Dimensions** 384" in m.value for m in at.markdown)
    assert "Example query" in [s.label for s in at.selectbox]


pytestmark = pytest.mark.ui
