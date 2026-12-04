"""Headless smoke test of the Streamlit UI in mock mode (no browser, no API, no Qdrant server).

The Semantic Search tab gets a Qdrant local-mode client instead of a server connection. AppTest re-runs only the
script; the view modules stay imported (as in a Streamlit server process), so services are replaced in them.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest
from ui_support import patch_ui

from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline_qdrant(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_MODE", "mock")
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))  # never the user's real traces
    monkeypatch.setenv("LEDGERWIZARD_EVAL_DIR", str(tmp_path / "rag_eval"))  # nor reports or spans
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    patch_ui(monkeypatch, connect=lambda: QdrantClient(":memory:"))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.mark.parametrize(
    "index, element, status",
    [
        (0, "success", "COMPLETE"),
        (1, "success", "COMPLETE"),
        (2, "warning", "PARTIAL"),
        (3, "success", "COMPLETE"),
    ],  # 3 = first FinBalance import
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


BAD_SUBMIT = {
    "type": "tool_use",
    "id": "t",
    "name": "submit_proposal",
    "input": {
        "entries": [
            {
                "entry_id": "E1",
                "date": "2026-03-03",
                "description": "x",
                "event_type": "supplier_invoice",
                "document_ref": "NW-118",
                "lines": [
                    {"account": "9999", "side": "debit", "amount": "800.00"},
                    {"account": "2000", "side": "credit", "amount": "800.00", "counterparty": "N"},
                ],
                "evidence": [{"doc_id": "D001", "quote": "Total due: EUR 800.00"}],
            }
        ]
    },
}
GIVE_UP = {"content": [{"type": "text", "text": "giving up"}], "stop_reason": "end_turn"}


@pytest.mark.parametrize(
    "script, status",
    [
        ([{"content": [BAD_SUBMIT]}] * 3, "INCOMPLETE"),  # retry limit: proposal kept, run unsuccessful
        ([GIVE_UP, GIVE_UP], "UNAVAILABLE"),  # no proposal at all
    ],
)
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
    assert [t.label for t in at.tabs][-3:] == [
        "🔎 Semantic search",
        "💬 Ask documents (RAG)",
        "📈 Evaluation & observability",
    ]
    assert any("is not indexed yet" in w.value for w in at.warning)
    assert any("**Dimensions** 384" in m.value for m in at.markdown)
    assert "Example query" in [s.label for s in at.selectbox]


pytestmark = pytest.mark.ui


# ------------------------------------------------ stateful conversations (review 12.1 F3/F4), real SQLite + layer

LANGGRAPH_LABEL = "LangGraph Agentic RAG (the same agent as an explicit LangGraph graph with ChatAnthropic)"
STATEFUL_LABEL = "Conversation thread (memory, checkpoints)"


@pytest.fixture
def saved(monkeypatch, tmp_path):
    """A temporary conversation database with a paused review, a published answer, a published abstention and a
    failed turn, made by the real conversation layer (in-memory Qdrant, fake vectors, offline stand-in model)."""
    from conftest import FakeEmbedder
    from test_unit_agentic import Model

    from ledger_wizard.config import Settings
    from ledger_wizard.ingestion import load_scenario
    from ledger_wizard.rag.conversation import ThreadConfig, ask_in_thread, new_thread_id, open_store
    from ledger_wizard.retrieval.store import index_scenario

    db = tmp_path / "conversations.sqlite"
    monkeypatch.setenv("LEDGERWIZARD_MEMORY_DB", str(db))
    client, embedder, scenario = QdrantClient(":memory:"), FakeEmbedder(dim=1024), load_scenario("a_normal")
    index_scenario(client, embedder, scenario, payload_index=False)
    out = {}
    with open_store(db) as store:
        for name, question, kw in (
            ("paused", "What is the total of invoice SI-0042?", {"review": True}),
            ("done", "What is the total of invoice NW-118?", {}),
            ("abstain", "Zebra quantum?", {}),
            ("failed", "What is due?", {"model_client": Model(RuntimeError("down"))}),
        ):
            out[name] = ask_in_thread(
                store,
                new_thread_id(),
                Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
                scenario,
                question,
                ThreadConfig(),
                new=True,
                settings=Settings(),
                **kw,
            )
    client.close()
    assert [t.status for t in out.values()] == ["paused", "completed", "completed", "failed"]
    return SimpleNamespace(db=db, **out)


def conversation(at, thread_id):
    """Open the stateful LangGraph view (a fresh AppTest is a restarted app) and select a saved conversation."""
    at.radio(key="rag_pipeline_a_normal").set_value(LANGGRAPH_LABEL).run()
    at.radio(key="rag_memory_a_normal").set_value(STATEFUL_LABEL).run()
    (box,) = [s for s in at.selectbox if s.label == "Conversation"]
    box.set_value(thread_id).run()
    assert not at.exception
    return at


def stored(saved, thread_id):
    from ledger_wizard.rag.conversation import open_store, thread_info

    with open_store(saved.db) as store:
        return thread_info(store, thread_id)


def all_text(at):
    return " ".join(e.value for e in [*at.success, *at.warning, *at.error, *at.info, *at.markdown, *at.caption])


def test_published_withheld_and_failed_turns_are_restored_after_a_restart(saved):
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.done.thread_id)
    assert any("Turn 1: completed." in s.value for s in at.success)
    assert any("**ANSWERED**" in s.value for s in at.success)  # the full published answer, from SQLite
    assert any(saved.done.result.answer.answer in m.value for m in at.markdown)
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.abstain.thread_id)
    assert any("**INSUFFICIENT EVIDENCE**" in w.value for w in at.warning)  # a published abstention
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.failed.thread_id)
    assert any("Turn 1: failed." in e.value for e in at.error) and not any(
        "**ANSWERED**" in s.value for s in at.success
    )
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.paused.thread_id)
    assert any("Pending review (turn 1)" in w.value for w in at.warning)
    assert not any("**ANSWERED**" in s.value for s in at.success)  # a candidate is not shown as a published answer


def test_a_review_can_be_approved_while_qdrant_is_unreachable(saved, monkeypatch):
    def refused():
        raise ConnectionError("connection refused")

    patch_ui(monkeypatch, connect=refused)
    st.cache_resource.clear()
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.paused.thread_id)
    assert "New questions need retrieval: Qdrant is not reachable" in all_text(at)
    assert [b for b in at.button if b.label == "Ask in this conversation"][0].disabled
    at.button(key=f"approve_{saved.paused.review['review_id']}").click().run()
    assert not at.exception
    info = stored(saved, saved.paused.thread_id)
    assert (info.status, len(info.memory)) == ("approved", 1)
    assert any("Turn 1: approved." in s.value for s in at.success)


def test_reject_and_delete_work_with_a_stale_index_and_missing_models(saved, monkeypatch):
    patch_ui(monkeypatch, is_model_cached=lambda *a: False, is_reranker_cached=lambda *a: False)
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.paused.thread_id)
    text = all_text(at)
    assert "is not indexed or the index is out of date" in text and "required model is not in the local cache" in text
    at.text_input(key=f"review_reason_{saved.paused.review['review_id']}").set_value("wrong invoice").run()
    at.button(key=f"reject_{saved.paused.review['review_id']}").click().run()
    info = stored(saved, saved.paused.thread_id)
    assert (info.status, info.log[0]["reason"], info.memory) == ("rejected", "wrong invoice", [])
    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.done.thread_id)
    at.button(key=f"delete_{saved.done.thread_id}").click().run()
    from ledger_wizard.rag.conversation import ThreadNotFoundError

    with pytest.raises(ThreadNotFoundError):
        stored(saved, saved.done.thread_id)


def test_a_click_on_a_view_that_changed_meanwhile_is_refused(saved):
    from ledger_wizard.config import Settings
    from ledger_wizard.ingestion import load_scenario
    from ledger_wizard.rag.conversation import decide_review, open_store

    at = conversation(AppTest.from_file(APP, default_timeout=30).run(), saved.paused.thread_id)
    p = saved.paused
    with open_store(saved.db) as store:  # someone else decides first (another tab of the same app)
        decide_review(
            store,
            p.thread_id,
            load_scenario("a_normal"),
            {"thread_id": p.thread_id, "turn": 1, "review_id": p.review["review_id"], "decision": "reject"},
            checkpoint_id=p.checkpoint_id,
            settings=Settings(),
        )
    at.button(key=f"approve_{p.review['review_id']}").click().run()
    assert any("no review is pending" in e.value or "stale action" in e.value for e in at.error)
    assert stored(saved, p.thread_id).status == "rejected"  # the earlier decision stands; nothing was published
