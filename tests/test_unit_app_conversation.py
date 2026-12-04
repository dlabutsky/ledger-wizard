"""Unit tests: the stateful conversation view of the RAG tab (Streamlit and the conversation API mocked).

Nothing runs on a rerun: every model call, decision and deletion needs its own button press and refers to the
checkpoint the user was shown. Saved conversations, reviews and deletion work without retrieval.
Real-SQLite AppTest coverage is in ``tests/test_app.py`` (ui).
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_unit_app_rag import AGENTIC_LIVE, AGENTIC_MOCK, LANGGRAPH, MCP_BACKEND, SCENARIO, STATEFUL, ui  # noqa: F401
from ui_support import patch_ui, texts

import app
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.rag.conversation import ConversationError, ThreadConfig, ThreadInfo, ThreadTurn
from ledger_wizard.retrieval.rerank import RERANK_MODEL
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import IndexStatus
from ledger_wizard.ui import common as common_ui
from ledger_wizard.ui import conversation as conversation_ui

pytestmark = pytest.mark.unit
TID, NEW_ID = "a" * 32, "n" * 32
CONFIG = {
    "retrieval": {"mode": "hybrid", "top_k": 5, "candidates": 20, "rrf_k": 60, "reranker": RERANK_MODEL},
    "agent": {"context_budget": 3000},
    "model": {"generation": "mock", "model": "claude-haiku-5-5"},
}
REVIEW = {
    "thread_id": TID,
    "turn": 2,
    "question": "Was it paid?",
    "review_id": "0" * 16,
    "config": CONFIG,
    "candidate": {"status": "answered", "answer": "EUR 1,000.00", "citations": [{"chunk_id": "c1", "quote": "q"}]},
    "verdict": {
        "outcome": "answered",
        "citation_state": "verified",
        "citation_problems": [],
        "error": "",
        "decided_by": "model",
        "citations": [
            {"chunk_id": "c1", "quote": "q", "verified": True, "problem": "", "doc_id": "D001"},
            {"chunk_id": "c9", "quote": "z", "verified": False, "problem": "not delivered", "doc_id": None},
        ],
    },
    "excerpts": [{"label": "S1", "chunk_id": "c1", "doc_id": "D001", "text": "Total due: EUR 1,000.00"}],
    "searches": [{"number": 1, "query": "paid", "doc_type": None, "status": "retrieved", "delivered": ["S1"]}],
    "usage": {"llm_calls": 2, "tool_calls": 2, "input_tokens": 0, "output_tokens": 0},
}
RESULT = SimpleNamespace(name="RECORDED RESULT")


def info(status="completed", review=None, turns=1, result=RESULT, reviewed=False, checkpoint="cp-1"):
    log = [
        {
            "turn": 1,
            "question": "What is due?",
            "status": "completed",
            "outcome": "answered",
            "citation_state": "verified",
            "reviewed": reviewed,
            "reason": "",
        }
    ]
    return ThreadInfo(
        TID,
        "unit",
        status,
        turns,
        "What is due?",
        checkpoint,
        12,
        "2026-12-02T10:00:00+00:00",
        [{"turn": 1, "question": "What is due?", "answer": "EUR 1,000.00"}],
        log,
        review,
        result,
        CONFIG,
    )


def turn(status="completed", thread_id=TID, recorded=True, checkpoint="cp-2"):
    result = SimpleNamespace(error="retrieval preflight failed: index out of date")
    return ThreadTurn(
        thread_id, 1, status, result, status in ("approved", "completed"), checkpoint_id=checkpoint, recorded=recorded
    )


@pytest.fixture
def conv(ui, monkeypatch):  # noqa: F811
    env = SimpleNamespace(
        threads=[],
        pressed=set(),
        choice=conversation_ui.NEW_THREAD,
        asked=[],
        decided=[],
        deleted=[],
        turn=turn(),
        error=None,
        store_error=None,
        shown=[],
        inspect=False,
    )
    ui.pipeline, ui.generation, ui.memory = LANGGRAPH, AGENTIC_MOCK, STATEFUL
    ui.boxes["Human"] = False
    ui.boxes["Inspect"] = False
    ui.st.button.side_effect = ui.col.button.side_effect = lambda label, **kw: label in env.pressed
    ui.st.selectbox.side_effect = lambda label, options, **kw: env.choice

    @contextmanager
    def fake_store():
        if env.store_error:
            raise env.store_error
        yield "SAVER"

    def act(log, value=None):
        def fn(*args, **kw):
            log.append((args, kw))
            if env.error:
                raise env.error
            return env.turn if value is None else value

        return fn

    patch_ui(monkeypatch, open_store=fake_store)
    patch_ui(monkeypatch, list_threads=lambda saver, scenario: env.threads)
    patch_ui(monkeypatch, ask_in_thread=act(env.asked))
    patch_ui(monkeypatch, decide_review=act(env.decided))
    patch_ui(monkeypatch, delete_thread=act(env.deleted, "deleted"))
    patch_ui(monkeypatch, new_thread_id=lambda: NEW_ID)
    patch_ui(monkeypatch, render_agentic_result=lambda r: env.shown.append(("result", r)))
    patch_ui(
        monkeypatch,
        render_graph=lambda r, graph=None, executed=frozenset(): env.shown.append(("graph", r, graph, set(executed))),
    )
    env.ui = ui
    return env


def press(conv, *labels):
    conv.pressed = set(labels)
    conv.ui.st.rerun.reset_mock()
    app.render_rag(SCENARIO, app.Settings(model="claude-haiku-5-5"))
    conv.pressed = set()


def test_a_new_conversation_starts_a_thread_only_on_click(conv):
    press(conv)
    assert conv.asked == [] and "outside Git; local storage only" in texts(conv.ui.st.caption)
    conv.ui.boxes["Human"] = True
    press(conv, "Start conversation")
    ((args, kw),) = conv.asked
    assert args == (
        "SAVER",
        NEW_ID,
        Retrieval(conv.ui.client, "EMBEDDER", "RERANKER", RetrievalSettings(top_k=5, candidates=20)),
        SCENARIO,
        "What is due?",
        ThreadConfig(AgentConfig(context_budget=3000)),
    )
    assert (kw["new"], kw["checkpoint_id"], kw["review"]) == (True, None, True)
    assert conv.ui.st.session_state[conversation_ui.THREAD_KEY] == {"unit": TID}
    conv.ui.st.rerun.assert_called_once()


def test_a_published_turn_is_shown_from_the_persisted_state(conv):
    conv.threads, conv.choice = [info(turns=1)], TID
    conv.ui.st.session_state[conversation_ui.THREAD_KEY] = {"unit": TID}
    press(conv)
    captions = texts(conv.ui.st.caption)
    assert f"Thread `{TID}` · status **completed** · 1 turn(s) · checkpoint `cp-1` (12 stored)" in captions
    assert "hybrid + rerank, top-k 5 of 20 candidates, context budget 3000, generation mock" in captions
    assert "Turn 1: completed." in texts(conv.ui.st.success)
    (_, result), (_, shown, graph, executed) = conv.shown
    assert result is shown is RESULT and graph is conversation_ui.DRAWING and executed == {"record_run", "publish"}
    _, options = conv.ui.st.selectbox.call_args.args
    fmt = conv.ui.st.selectbox.call_args.kwargs["format_func"]
    assert options == [conversation_ui.NEW_THREAD, TID] and conv.ui.st.selectbox.call_args.kwargs["index"] == 1
    assert (
        fmt(conversation_ui.NEW_THREAD) == conversation_ui.NEW_THREAD
        and fmt(TID) == "aaaaaaaa · completed · 1 turn(s) · “What is due?”"
    )
    assert conversation_ui.memory_rows(info())[0]["Published answer (context only, not evidence)"] == "EUR 1,000.00"
    assert conversation_ui.turn_log_rows(info())[0] | {"Question": ""} == {
        "Turn": 1,
        "Question": "",
        "Status": "completed",
        "Outcome": "answered",
        "Citations": "verified",
        "Reviewed": "no",
        "Reason": "",
    }
    assert conv.asked == []  # displaying never runs anything


@pytest.mark.parametrize("status, element", [("rejected", "error"), ("failed", "error"), ("paused", "warning")])
def test_unpublished_candidates_are_never_shown_as_answers(conv, status, element):
    conv.threads, conv.choice = (
        [info(status, REVIEW if status == "paused" else None, reviewed=status == "rejected")],
        TID,
    )
    press(conv)
    assert f"Turn 1: {status}." in texts(getattr(conv.ui.st, element)) and conv.shown == []
    inspect = [c for c in conv.ui.st.checkbox.call_args_list if c.args[0].startswith("Inspect")]
    assert inspect and inspect[0].kwargs["key"] == f"inspect_{TID}_cp-1"
    conv.ui.boxes["Inspect"] = True  # the reviewer may look at the withheld candidate on purpose
    press(conv)
    (_, result), (_, _, _, executed) = conv.shown
    expected = {"record_run"} | ({"publish"} if status != "paused" else set())
    expected |= {"human_review"} if status in ("paused", "rejected") else set()
    assert result is RESULT and executed == expected


def test_an_interrupted_turn_or_a_missing_record_is_explained(conv):
    interrupted = info("interrupted", result=None)
    interrupted.memory = []
    conv.threads, conv.choice = [interrupted], TID
    press(conv, "Ask in this conversation")
    assert "did not finish" in texts(conv.ui.st.warning) and conv.asked == []
    assert "No result was recorded for this turn." in texts(conv.ui.st.caption)
    assert conv.ui.st.button.call_args_list[-1].kwargs["disabled"] is True


@pytest.mark.parametrize("button, verdict", [("✅ Approve and publish", "approve"), ("⛔ Reject", "reject")])
def test_a_decision_refers_to_the_checkpoint_the_reviewer_saw(conv, button, verdict):
    conv.threads, conv.choice = [info("paused", REVIEW, turns=2)], TID
    press(conv)  # the reviewer is shown checkpoint cp-1
    assert conv.decided == [] and "Pending review (turn 2)" in texts(conv.ui.st.warning)
    assert "Produced with: hybrid + rerank" in texts(conv.ui.st.caption)
    assert conv.ui.st.button.call_args_list[-1].kwargs["disabled"] is True  # no new question while paused
    conv.threads = [info("paused", REVIEW, turns=2, checkpoint="cp-9")]  # meanwhile the thread moved on elsewhere
    press(conv, button)
    ((args, kw),) = conv.decided
    assert args[:3] == ("SAVER", TID, SCENARIO) and kw["checkpoint_id"] == "cp-1"  # never silently the latest
    assert args[3] == {
        "thread_id": TID,
        "turn": 2,
        "review_id": "0" * 16,
        "decision": verdict,
        "reason": "What is due?",
    }  # the (mocked) reason field returns the question text
    assert conv.asked == [] and conv.ui.st.rerun.called


def test_review_rows_show_each_citation_check_and_its_excerpt():
    assert conversation_ui.review_rows(REVIEW) == [
        {"Chunk": "c1", "Source": "S1 · D001", "Quote": "q", "Verified": "✅", "Problem": ""},
        {"Chunk": "c9", "Source": "not delivered", "Quote": "z", "Verified": "❌", "Problem": "not delivered"},
    ]


def test_a_review_without_citations_has_no_citation_table(conv):
    review = REVIEW | {"verdict": REVIEW["verdict"] | {"citations": []}}
    conv.threads, conv.choice = [info("paused", review, turns=2)], TID
    press(conv)
    shown = [c.args[0] for c in conv.ui.st.dataframe.call_args_list]
    assert not any("Chunk" in (rows[0] if rows else {}) for rows in shown)


def test_delete_refers_to_the_checkpoint_shown_and_clears_the_selection(conv):
    conv.threads, conv.choice = [info()], TID
    press(conv, "🗑 Delete this conversation and its checkpoints")
    assert conv.deleted == [(("SAVER", TID), {"checkpoint_id": "cp-1"})]
    assert conv.ui.st.session_state[conversation_ui.THREAD_KEY] == {"unit": None}


def test_a_follow_up_refers_to_the_checkpoint_shown(conv):
    conv.threads, conv.choice = [info()], TID
    press(conv, "Ask in this conversation")
    ((_, kw),) = conv.asked
    assert (kw["new"], kw["checkpoint_id"]) == (False, "cp-1")


def test_a_question_refused_before_it_ran_stays_visible(conv):
    conv.turn = turn("failed", thread_id=NEW_ID, recorded=False, checkpoint="")
    press(conv, "Start conversation")
    assert conv.ui.st.session_state[conversation_ui.ATTEMPT_KEY]["thread_id"] is None
    assert conv.ui.st.session_state[conversation_ui.THREAD_KEY] == {"unit": None}  # no thread was created
    press(conv)  # the rerun shows what happened
    assert "Not run: “What is due?” — retrieval preflight failed: index out of date. Nothing was recorded" in texts(
        conv.ui.st.error
    )
    conv.threads, conv.choice = [info()], TID
    conv.turn = turn("failed", recorded=False, checkpoint="cp-1")
    press(conv, "Ask in this conversation")
    press(conv)
    assert texts(conv.ui.st.error).count("Not run:") == 2  # once per render, for the conversation it belongs to
    conv.turn = turn("completed")
    press(conv, "Ask in this conversation")
    assert conversation_ui.ATTEMPT_KEY not in conv.ui.st.session_state


@pytest.mark.parametrize(
    "error, shown", [(ConversationError("stale action"), "stale action"), (RuntimeError("boom"), "RuntimeError: boom")]
)
def test_refused_or_failed_actions_are_reported(conv, error, shown):
    conv.threads, conv.choice, conv.error = [info()], TID, error
    press(conv, "Ask in this conversation")
    assert shown in texts(conv.ui.st.error) and not conv.ui.st.rerun.called


def test_an_unavailable_store_is_reported(conv):
    conv.store_error = OSError("read-only")
    press(conv, "Start conversation")
    assert "could not be opened: OSError: read-only" in texts(conv.ui.st.error) and conv.asked == []


@pytest.mark.parametrize(
    "question, numbers, warning",
    [
        ("", {}, "Enter a question."),
        ("What is due?", {"Final top-k": 10, "Candidate depth": 5}, "Candidate depth must be at least"),
    ],
)
def test_invalid_questions_and_settings_are_not_sent(conv, question, numbers, warning):
    conv.ui.question = question
    conv.ui.numbers |= numbers
    press(conv, "Start conversation")
    assert warning in texts(conv.ui.st.warning) and conv.asked == []


@pytest.mark.parametrize(
    "setup, problem",
    [
        (
            lambda c, mp: patch_ui(mp, get_qdrant=MagicMock(side_effect=ConnectionError("refused"))),
            "Qdrant is not reachable",
        ),
        (lambda c, mp: setattr(c.ui, "status", IndexStatus("stale", 3)), "is not indexed or the index is out of date"),
        (lambda c, mp: setattr(c.ui, "status", RuntimeError("scroll failed")), "the index status could not be read"),
    ],
)
def test_saved_conversations_work_without_retrieval(conv, monkeypatch, setup, problem):
    setup(conv, monkeypatch)
    conv.threads, conv.choice = [info("paused", REVIEW, turns=2)], TID
    press(conv, "✅ Approve and publish", "Ask in this conversation")
    assert "New questions need retrieval: " in texts(conv.ui.st.warning) and problem in texts(conv.ui.st.warning)
    assert len(conv.decided) == 1 and conv.asked == []  # the decision ran; a new question cannot
    assert conv.ui.st.button.call_args_list[-1].kwargs["disabled"] is True


def test_missing_models_block_only_new_questions(conv):
    conv.ui.model_cached = False
    conv.threads, conv.choice = [info()], TID
    press(conv, "🗑 Delete this conversation and its checkpoints", "Ask in this conversation")
    assert len(conv.deleted) == 1 and conv.asked == []


def test_a_live_turn_needs_its_own_confirmation(conv):
    conv.ui.generation = AGENTIC_LIVE
    conv.ui.boxes["I"] = True
    press(conv, "Start conversation")
    keys = [c.kwargs.get("key") for c in conv.ui.st.checkbox.call_args_list if c.args[0].startswith("I allow")]
    assert keys[-1].startswith("rag_live_langgraph_unit_thread_") and keys[-1].endswith("_0") and len(conv.asked) == 1
    assert conv.ui.st.session_state[common_ui.CONSENT_NONCE] == 1  # used up by this turn
    conv.ui.st.checkbox.reset_mock()
    press(conv)
    assert [c.kwargs["key"] for c in conv.ui.st.checkbox.call_args_list if c.args[0].startswith("I allow")][
        -1
    ].endswith("_1")


def test_mcp_turns_open_one_server_per_question(conv, monkeypatch):
    launched = []

    class FakeMcp:
        def __init__(self, target, scenario, config):
            launched.append(target)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            launched.append("closed")

    patch_ui(monkeypatch, McpRetrieval=FakeMcp)
    patch_ui(monkeypatch, server_parameters=lambda name, config, url: ("params", name))
    patch_ui(monkeypatch, missing_models=lambda mode, rerank, index: [])
    conv.ui.backend = MCP_BACKEND
    press(conv, "Start conversation")
    ((args, kw),) = conv.asked
    assert launched == [("params", "unit"), "closed"] and isinstance(kw["retrieval_backend"], FakeMcp)
    assert (args[2].embedder, args[2].reranker) == (None, RERANK_MODEL)


def test_a_click_on_a_review_that_is_gone_is_still_answered_and_refused_by_the_layer(conv):
    conv.threads, conv.choice = [info("paused", REVIEW, turns=2)], TID
    press(conv)  # shown: cp-1 with the pending review
    conv.threads = [info("rejected", None, turns=2, checkpoint="cp-5")]  # decided elsewhere meanwhile
    conv.ui.st.session_state |= {"reject_" + "0" * 16: True, "review_reason_" + "0" * 16: "dup"}
    conv.error = ConversationError("no review is pending in this conversation")
    press(conv)  # the old button is no longer drawn, but its click is not dropped silently
    ((args, kw),) = conv.decided
    assert args[3]["decision"] == "reject" and args[3]["reason"] == "dup" and kw["checkpoint_id"] == "cp-1"
    assert "no review is pending" in texts(conv.ui.st.error)
    conv.decided.clear()
    conv.ui.st.session_state["reject_" + "0" * 16] = False
    press(conv)
    assert conv.decided == []  # without a click, nothing happens


def test_a_selection_that_was_deleted_elsewhere_is_explained(conv):
    conv.ui.st.session_state[conversation_ui.THREAD_KEY] = {"unit": TID}
    press(conv)
    assert "no longer exists (it was deleted)" in texts(conv.ui.st.info)
