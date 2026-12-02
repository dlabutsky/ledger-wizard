"""Unit tests: the stateful conversation view of the RAG tab (Streamlit and the conversation API mocked).

Nothing runs on a rerun: every model call, decision and deletion needs its own button press.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from test_unit_app import texts
from test_unit_app_rag import AGENTIC_LIVE, AGENTIC_MOCK, LANGGRAPH, MCP_BACKEND, SCENARIO, STATEFUL, ui  # noqa: F401

import app
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.rag.conversation import ConversationError, ThreadConfig, ThreadInfo, ThreadTurn
from ledger_wizard.retrieval.rerank import RERANK_MODEL

pytestmark = pytest.mark.unit
TID, NEW_ID = "a" * 32, "n" * 32
REVIEW = {
    "thread_id": TID, "turn": 2, "question": "Was it paid?", "review_id": "0" * 16,
    "candidate": {"status": "answered", "answer": "EUR 1,000.00", "citations": [{"chunk_id": "c1", "quote": "q"}]},
    "verdict": {"outcome": "answered", "citation_state": "verified", "citation_problems": [], "error": "",
                "decided_by": "model", "citations": [
                    {"chunk_id": "c1", "quote": "q", "verified": True, "problem": "", "doc_id": "D001"},
                    {"chunk_id": "c9", "quote": "z", "verified": False, "problem": "not delivered", "doc_id": None}]},
    "excerpts": [{"label": "S1", "chunk_id": "c1", "doc_id": "D001", "text": "Total due: EUR 1,000.00"}],
    "searches": [{"number": 1, "query": "paid", "doc_type": None, "status": "retrieved", "delivered": ["S1"]}],
    "usage": {"llm_calls": 2, "tool_calls": 2, "input_tokens": 0, "output_tokens": 0},
}


def info(status="completed", review=None, turns=1):
    return ThreadInfo(TID, "unit", status, turns, "What is due?", "cp-1", 12, "2026-12-02T10:00:00+00:00",
                      [{"turn": 1, "question": "What is due?", "answer": "EUR 1,000.00"}],
                      [{"turn": 1, "question": "What is due?", "status": "completed", "outcome": "answered",
                        "citation_state": "verified", "reviewed": False, "reason": ""}], review)


def turn(status="completed", thread_id=TID, number=1):
    return ThreadTurn(thread_id, number, status, result=SimpleNamespace(name="RESULT"), published=True)


@pytest.fixture
def conv(ui, monkeypatch):  # noqa: F811
    env = SimpleNamespace(threads=[], pressed=set(), choice=app.NEW_THREAD, asked=[], decided=[], deleted=[],
                          opened=[], turn=turn(), error=None, store_error=None, shown=[])
    ui.pipeline, ui.generation, ui.memory = LANGGRAPH, AGENTIC_MOCK, STATEFUL
    ui.boxes["Human"] = False
    ui.st.button.side_effect = ui.col.button.side_effect = lambda label, **kw: label in env.pressed
    ui.st.selectbox.side_effect = lambda label, options, **kw: env.choice

    @contextmanager
    def fake_store():
        if env.store_error:
            raise env.store_error
        env.opened.append("open")
        yield "SAVER"

    def act(log, value=None):
        def fn(*args, **kw):
            log.append((args, kw))
            if env.error:
                raise env.error
            return env.turn if value is None else value
        return fn

    monkeypatch.setattr(app, "open_store", fake_store)
    monkeypatch.setattr(app, "list_threads", lambda saver, scenario: env.threads)
    monkeypatch.setattr(app, "ask_in_thread", act(env.asked))
    monkeypatch.setattr(app, "decide_review", act(env.decided))
    monkeypatch.setattr(app, "delete_thread", act(env.deleted, "deleted"))
    monkeypatch.setattr(app, "new_thread_id", lambda: NEW_ID)
    monkeypatch.setattr(app, "_render_agentic_result", lambda r: env.shown.append(("result", r)))
    monkeypatch.setattr(app, "_render_graph", lambda r: env.shown.append(("graph", r)))
    env.ui = ui
    return env


def press(conv, *labels):
    conv.pressed = set(labels)
    app.render_rag(SCENARIO, app.Settings(model="claude-haiku-5-5"))
    conv.pressed = set()


def test_a_new_conversation_starts_a_thread_only_on_click(conv):
    press(conv)
    assert conv.asked == [] and "outside Git" in texts(conv.ui.st.caption)
    conv.ui.boxes["Human"] = True
    press(conv, "Start conversation")
    (args, kw), = conv.asked
    assert args[:7] == ("SAVER", NEW_ID, conv.ui.client, "EMBEDDER", SCENARIO, "What is due?", ThreadConfig(
        reranker=RERANK_MODEL, agent=AgentConfig(context_budget=3000), candidates=20, top_k=5))
    assert (kw["new"], kw["review"], kw["reranker"]) == (True, True, "RERANKER")
    state = conv.ui.st.session_state
    assert state[app.THREAD_KEY] == {"unit": TID} and state[app.TURN_KEY] is conv.turn
    conv.ui.st.rerun.assert_called_once()


def test_the_selected_thread_shows_status_memory_and_the_last_turn(conv):
    conv.threads, conv.choice = [info(turns=1)], TID
    conv.ui.st.session_state |= {app.TURN_KEY: turn("completed"), app.THREAD_KEY: {"unit": TID}}
    press(conv)
    captions = texts(conv.ui.st.caption)
    assert f"Thread `{TID}` · status **completed** · 1 turn(s) · checkpoint `cp-1` (12 stored)" in captions
    assert "Turn 1: completed." in texts(conv.ui.st.success)
    assert [k for k, _ in conv.shown] == ["result", "graph"] and conv.asked == []
    _, options = conv.ui.st.selectbox.call_args.args
    fmt = conv.ui.st.selectbox.call_args.kwargs["format_func"]
    assert options == [app.NEW_THREAD, TID] and conv.ui.st.selectbox.call_args.kwargs["index"] == 1
    assert fmt(app.NEW_THREAD) == app.NEW_THREAD and fmt(TID) == f"aaaaaaaa · completed · 1 turn(s) · “What is due?”"
    assert app.memory_rows(info())[0]["Published answer (context only, not evidence)"] == "EUR 1,000.00"
    assert app.turn_log_rows(info())[0] | {"Question": ""} == {"Turn": 1, "Question": "", "Status": "completed",
                                                               "Outcome": "answered", "Citations": "verified",
                                                               "Reviewed": "no", "Reason": ""}
    conv.ui.st.session_state[app.TURN_KEY] = turn("completed", number=0)  # an older turn is not shown
    conv.shown.clear()
    press(conv)
    assert conv.shown == []


def test_a_thread_without_memory_or_a_matching_turn(conv):
    empty = info()
    empty.memory = []
    conv.threads, conv.choice = [empty], TID
    press(conv)
    assert conv.shown == []


@pytest.mark.parametrize("button, verdict", [("✅ Approve and publish", "approve"), ("⛔ Reject", "reject")])
def test_a_pending_review_is_decided_only_by_its_buttons(conv, button, verdict):
    conv.threads, conv.choice = [info("paused", REVIEW, turns=2)], TID
    press(conv)
    assert conv.decided == [] and "Pending review (turn 2)" in texts(conv.ui.st.warning)
    assert conv.ui.st.button.call_args_list[-1].kwargs["disabled"] is True  # no new question while paused
    press(conv, button)
    (args, kw), = conv.decided
    assert args[:3] == ("SAVER", TID, SCENARIO) and kw["checkpoint_id"] == "cp-1"
    assert args[4] == {"thread_id": TID, "turn": 2, "review_id": "0" * 16, "decision": verdict,
                       "reason": "What is due?"}  # the (mocked) reason field returns the question text
    assert conv.asked == [] and conv.ui.st.rerun.called


def test_review_rows_show_each_citation_check_and_its_excerpt():
    assert app.review_rows(REVIEW) == [
        {"Chunk": "c1", "Source": "S1 · D001", "Quote": "q", "Verified": "✅", "Problem": ""},
        {"Chunk": "c9", "Source": "not delivered", "Quote": "z", "Verified": "❌", "Problem": "not delivered"}]


def test_a_review_without_citations_has_no_citation_table(conv):
    review = REVIEW | {"verdict": REVIEW["verdict"] | {"citations": []}}
    conv.threads, conv.choice = [info("paused", review, turns=2)], TID
    press(conv)
    shown = [c.args[0] for c in conv.ui.st.dataframe.call_args_list]
    assert app.review_rows(REVIEW) not in shown and not any("Chunk" in (rows[0] if rows else {}) for rows in shown)


def test_delete_removes_the_thread_and_clears_the_selection(conv):
    conv.threads, conv.choice = [info()], TID
    press(conv, f"🗑 Delete this conversation and its checkpoints")
    assert conv.deleted == [(("SAVER", TID), {})] and conv.ui.st.session_state[app.THREAD_KEY] == {"unit": None}


def test_an_unfinished_turn_blocks_new_questions(conv):
    conv.threads, conv.choice = [info("interrupted")], TID
    press(conv, "Ask in this conversation")
    assert "did not finish" in texts(conv.ui.st.warning) and conv.asked == []


@pytest.mark.parametrize("error, shown", [(ConversationError("stale decision"), "stale decision"),
                                          (RuntimeError("boom"), "RuntimeError: boom")])
def test_refused_or_failed_actions_are_reported(conv, error, shown):
    conv.threads, conv.choice, conv.error = [info()], TID, error
    press(conv, "Ask in this conversation")
    assert shown in texts(conv.ui.st.error) and not conv.ui.st.rerun.called


def test_an_unavailable_store_is_reported(conv):
    conv.store_error = OSError("read-only")
    press(conv, "Start conversation")
    assert "could not be opened: OSError: read-only" in texts(conv.ui.st.error) and conv.asked == []


@pytest.mark.parametrize("question, numbers, warning", [
    ("", {}, "Enter a question."),
    ("What is due?", {"Final top-k": 10, "Candidate depth": 5}, "Candidate depth must be at least"),
])
def test_invalid_questions_and_settings_are_not_sent(conv, question, numbers, warning):
    conv.ui.question = question
    conv.ui.numbers |= numbers
    press(conv, "Start conversation")
    assert warning in texts(conv.ui.st.warning) and conv.asked == []


def test_a_live_turn_needs_its_own_confirmation(conv):
    conv.ui.generation = AGENTIC_LIVE
    conv.ui.boxes["I"] = True
    press(conv, "Start conversation")
    keys = [c.kwargs.get("key") for c in conv.ui.st.checkbox.call_args_list]
    assert "rag_live_turn_unit_0" in keys and len(conv.asked) == 1
    assert conv.ui.st.session_state[app.CONSENT_NONCE] == 1  # used up by this turn
    press(conv)
    assert "rag_live_turn_unit_1" in [c.kwargs.get("key") for c in conv.ui.st.checkbox.call_args_list]


def test_mcp_turns_open_one_server_per_question(conv, monkeypatch):
    launched = []

    class FakeMcp:
        def __init__(self, target, scenario, config):
            launched.append(target)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            launched.append("closed")

    monkeypatch.setattr(app, "McpRetrieval", FakeMcp)
    monkeypatch.setattr(app, "server_parameters", lambda name, config, url: ("params", name))
    monkeypatch.setattr(app, "missing_models", lambda mode, rerank, index: [])
    conv.ui.backend = MCP_BACKEND
    press(conv, "Start conversation")
    (args, kw), = conv.asked
    assert launched == [("params", "unit"), "closed"] and isinstance(kw["retrieval_backend"], FakeMcp)
    assert (args[3], kw["reranker"]) == (None, RERANK_MODEL)
