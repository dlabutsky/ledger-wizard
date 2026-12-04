"""Conversation threads (LangGraph checkpoints, bounded memory) and their human review. Every action names the checkpoint the user saw; the conversation layer decides, this module only shows."""

from __future__ import annotations

import dataclasses

import streamlit as st

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.conversation import (
    DRAWING,
    MEMORY_CHARS,
    MEMORY_TURNS,
    ConversationError,
    ThreadConfig,
    ThreadInfo,
    ThreadTurn,
    ask_in_thread,
    decide_review,
    default_db_path,
    delete_thread,
    list_threads,
    new_thread_id,
    open_store,
)
from ledger_wizard.retrieval.chunking import ChunkingConfig
from ledger_wizard.ui.answers import render_agentic_result, render_graph
from ledger_wizard.ui.common import AGENT, build_retrieval, mcp_backend, retrieval_settings, spend_consent

NEW_THREAD = "➕ New conversation"

THREAD_KEY = "conversation_thread"  # scenario -> selected thread id

SHOWN_KEY = "conversation_shown"  # thread id -> what the user was shown: checkpoint and pending review (if any)

ATTEMPT_KEY = "conversation_attempt"  # the last question refused before it ran (nothing recorded)

TURN_BANNER = {  # latest persisted status -> (streamlit element name, text)
    "paused": ("warning", "Awaiting human review: the candidate below is not published and not in memory."),
    "approved": ("success", "Published after review (an answered question is also added to memory)."),
    "completed": ("success", "Published without review (an answered question is also added to memory)."),
    "rejected": ("error", "Rejected by the reviewer: withheld, not published, not in memory."),
    "failed": (
        "error",
        "Not publishable (failed generation, limit, retrieval or citation checks): nothing was "
        "published or remembered.",
    ),
    "interrupted": (
        "warning",
        "The last turn did not finish (for example, the checkpoint store failed); start a new conversation.",
    ),
}


def thread_config(params: dict) -> ThreadConfig:
    return ThreadConfig(
        agent=dataclasses.replace(AGENT, context_budget=params["budget"]), generation=params["generation"]
    )


def thread_label(info: ThreadInfo) -> str:
    return f"{info.thread_id[:8]} · {info.status} · {info.turns} turn(s) · “{info.last_question[:50]}”"


def thread_settings(config: dict) -> str:
    """A thread's own retrieval and model settings, as the user would set them in the controls above."""
    r, m = config["retrieval"], config["model"]
    return (
        f"{r['mode']}{' + rerank' if r['reranker'] else ''}, top-k {r['top_k']} of {r['candidates']} candidates, "
        f"context budget {config['agent']['context_budget']}, generation {m['generation']} (`{m['model']}`)"
    )


def memory_rows(info: ThreadInfo) -> list[dict]:
    return [
        {"Turn": m["turn"], "Question": m["question"], "Published answer (context only, not evidence)": m["answer"]}
        for m in info.memory
    ]


def turn_log_rows(info: ThreadInfo) -> list[dict]:
    return [
        {
            "Turn": r["turn"],
            "Question": r["question"][:80],
            "Status": r["status"],
            "Outcome": r["outcome"],
            "Citations": r["citation_state"],
            "Reviewed": "yes" if r["reviewed"] else "no",
            "Reason": r["reason"],
        }
        for r in info.log
    ]


def review_rows(review: dict) -> list[dict]:
    """The deterministic citation checks of a pending candidate, with the excerpts each citation points to."""
    texts_ = {e["chunk_id"]: f"{e['label']} · {e['doc_id']}" for e in review["excerpts"]}
    return [
        {
            "Chunk": c["chunk_id"],
            "Source": texts_.get(c["chunk_id"], "not delivered"),
            "Quote": c["quote"],
            "Verified": "✅" if c["verified"] else "❌",
            "Problem": c["problem"],
        }
        for c in review["verdict"]["citations"]
    ]


def _render_review(info: ThreadInfo) -> tuple[str, str] | None:
    """The pending review: what the reviewer decides on. Returns (decision, reason) when a button was pressed."""
    review = info.review
    st.warning(
        f"**Pending review (turn {review['turn']})** — not published, not in memory. Deterministic checks "
        f"passed: outcome `{review['verdict']['outcome']}`, citations `{review['verdict']['citation_state']}`. "
        "Approving publishes this exact candidate; rejecting withholds it. Neither calls the model or retrieval."
    )
    st.markdown(
        f"**Question:** {review['question']}  \n**Candidate ({review['candidate']['status']}):** "
        f"{review['candidate']['answer']}"
    )
    st.caption(f"Produced with: {thread_settings(review['config'])}.")
    if review["verdict"]["citations"]:
        st.dataframe(review_rows(review), hide_index=True)
    with st.expander(f"Cited excerpts ({len(review['excerpts'])}) and search history ({len(review['searches'])})"):
        for e in review["excerpts"]:
            st.caption(f"{e['label']} · {e['doc_id']} · {e['chunk_id']}")
            st.code(e["text"], language=None)
        st.dataframe(
            [
                {
                    "#": s["number"],
                    "Query": s["query"],
                    "Filter": s["doc_type"] or "",
                    "Status": s["status"],
                    "New excerpts": ", ".join(s["delivered"]),
                }
                for s in review["searches"]
            ],
            hide_index=True,
        )
    reason = st.text_input("Reason (optional, recorded with the decision)", key=f"review_reason_{review['review_id']}")
    approve, reject = st.columns(2)
    if approve.button("✅ Approve and publish", key=f"approve_{review['review_id']}"):
        return "approve", reason
    if reject.button("⛔ Reject", key=f"reject_{review['review_id']}"):
        return "reject", reason
    return None


def _render_latest(info: ThreadInfo) -> None:
    """The latest turn as persisted: its status, and its recorded result. Only a published result is shown as an
    answer; a paused, rejected or failed candidate stays behind an explicit 'inspect' switch."""
    kind, text = TURN_BANNER[info.status]
    getattr(st, kind)(f"**Turn {info.turns}: {info.status}.** {text}")
    r = info.result
    if r is None:
        st.caption("No result was recorded for this turn.")
        return
    nodes = {"record_run"} | (
        {"human_review"}
        if info.review or (info.log and info.log[-1]["turn"] == info.turns and info.log[-1]["reviewed"])
        else set()
    )
    nodes |= {"publish"} if info.status in ("approved", "completed", "rejected", "failed") else set()
    if info.status in ("approved", "completed"):
        render_agentic_result(r)
        render_graph(r, DRAWING, nodes)
    elif st.checkbox(
        "Inspect the unpublished candidate (reviewer view)",
        value=False,
        key=f"inspect_{info.thread_id}_{info.checkpoint_id}",
    ):
        render_agentic_result(r)
        render_graph(r, DRAWING, nodes)


def _conversation_action(
    action: tuple[str, str],
    scenario: Scenario,
    settings: Settings,
    client,
    params: dict,
    config: ThreadConfig,
    review: bool,
    info: ThreadInfo | None,
    seen: str | None,
    seen_review: dict | None,
) -> ThreadTurn | None:
    """Run one user action against what the user saw (``seen`` checkpoint, ``seen_review``); the conversation
    layer refuses it if the thread has moved on, is busy, or its inputs changed."""
    kind, reason = action
    with open_store() as saver:
        if kind == "delete":
            delete_thread(saver, info.thread_id, checkpoint_id=seen)
            return None
        if kind in ("approve", "reject"):  # the thread's own recorded configuration; no retrieval needed
            decision = {
                "thread_id": info.thread_id,
                "turn": seen_review["turn"],
                "review_id": seen_review["review_id"],
                "decision": kind,
                "reason": reason,
            }
            return decide_review(saver, info.thread_id, scenario, decision, checkpoint_id=seen, settings=settings)
        if params["generation"] == "live":
            spend_consent()  # one confirmation, one turn
        rsettings = retrieval_settings(params, ChunkingConfig())  # the app's chunking, as in the stateless path
        retrieval = build_retrieval(client, params["backend"], rsettings, params["rerank"])
        thread_id = info.thread_id if info else new_thread_id()
        args = (saver, thread_id, retrieval, scenario, params["question"], config)
        kw = dict(new=info is None, checkpoint_id=seen, review=review, settings=settings)
        if params["backend"] == "mcp":  # one server process for this question; closed when the turn ends or pauses
            with mcp_backend(scenario, rsettings, params["rerank"]) as backend:
                return ask_in_thread(*args, retrieval_backend=backend, **kw)
        return ask_in_thread(*args, **kw)


def render_conversation(
    scenario: Scenario,
    settings: Settings,
    client,
    params: dict,
    chunking: ChunkingConfig,
    can_ask: bool,
    retrieval_problem: str = "",
) -> None:
    """Stateful LangGraph mode: threads with bounded memory, SQLite checkpoints and optional human review. Listing,
    inspecting, deciding and deleting need no retrieval; only a new question does. Every model call, decision and
    deletion needs a button press and refers to the checkpoint the user saw; a rerun only reads stored state."""
    config = thread_config(params)
    st.caption(
        f"Each conversation is a LangGraph thread bound to this scenario and its settings, checkpointed in "
        f"SQLite (`{default_db_path()}`, outside Git; local storage only). The last {MEMORY_TURNS} published "
        f"answers (at most {MEMORY_CHARS:,} characters) are given to the model as context, never as evidence: "
        "each question searches and cites anew."
    )
    review = st.checkbox("Human review before publishing", value=False, key=f"conv_review_{scenario.name}")
    selected = st.session_state.setdefault(THREAD_KEY, {})
    shown = st.session_state.setdefault(SHOWN_KEY, {})
    try:
        with open_store() as saver:
            threads = {t.thread_id: t for t in list_threads(saver, scenario.name)}
    except Exception as exc:
        st.error(f"The conversation store could not be opened: {type(exc).__name__}: {exc}")
        return
    options = [NEW_THREAD, *threads]
    current = selected.get(scenario.name)
    choice = st.selectbox(
        "Conversation",
        options,
        index=options.index(current) if current in options else 0,
        format_func=lambda i: i if i == NEW_THREAD else thread_label(threads[i]),
    )
    info = threads.get(choice)
    if current and current not in threads:
        st.info("The conversation selected earlier no longer exists (it was deleted).")
    selected[scenario.name] = info.thread_id if info else None
    seen, seen_review, action = None, None, None
    if info:  # an action pressed in this run refers to what the previous run showed, never silently to the latest
        pending = {"turn": info.review["turn"], "review_id": info.review["review_id"]} if info.review else None
        before = shown.get(info.thread_id, {"checkpoint": info.checkpoint_id, "review": pending})
        seen, seen_review = before["checkpoint"], before["review"]
        shown[info.thread_id] = {"checkpoint": info.checkpoint_id, "review": pending}
        if seen_review and seen_review != pending:  # the review the user saw is gone: still answer their click
            rid = seen_review["review_id"]
            for verdict in ("approve", "reject"):
                if st.session_state.get(f"{verdict}_{rid}"):
                    action = (verdict, st.session_state.get(f"review_reason_{rid}", ""))
    if info:
        st.caption(
            f"Thread `{info.thread_id}` · status **{info.status}** · {info.turns} turn(s) · checkpoint "
            f"`{info.checkpoint_id}` ({info.checkpoints} stored) · memory {len(info.memory)}/{MEMORY_TURNS} · "
            f"updated {info.updated_at}"
        )
        st.caption(
            f"This conversation's settings: {thread_settings(info.config)}. A follow-up must use the same settings."
        )
        if info.memory:
            st.dataframe(memory_rows(info), hide_index=True)
        with st.expander(f"Turn log ({len(info.log)})"):
            st.dataframe(turn_log_rows(info), hide_index=True)
        _render_latest(info)
        if info.review:
            action = _render_review(info) or action
        if st.button("🗑 Delete this conversation and its checkpoints", key=f"delete_{info.thread_id}"):
            action = ("delete", "")
    attempt = st.session_state.get(ATTEMPT_KEY)
    if attempt and (attempt["scenario"], attempt["thread_id"], attempt["checkpoint_id"]) == (
        scenario.name,
        info.thread_id if info else None,
        info.checkpoint_id if info else "",
    ):
        st.error(f"Not run: “{attempt['question']}” — {attempt['error']}. Nothing was recorded and no turn was used.")
    if retrieval_problem:
        st.warning(
            f"New questions need retrieval: {retrieval_problem} Saved conversations, reviews and deletion still work."
        )
    blocked = (info is not None and info.status in ("paused", "interrupted")) or not can_ask
    if (
        st.button("Ask in this conversation" if info else "Start conversation", type="primary", disabled=blocked)
        and not blocked
    ):
        if not params["question"]:
            st.warning("Enter a question.")
        elif params["candidates"] < params["top_k"]:
            st.warning("Candidate depth must be at least the final top-k.")
        else:
            action = ("ask", "")
    if action is None:
        return
    try:
        turn = _conversation_action(action, scenario, settings, client, params, config, review, info, seen, seen_review)
    except (ConversationError, ValueError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"{type(exc).__name__}: {exc}")
        return
    if turn is not None and not turn.recorded:  # refused before it ran: keep the attempt visible after the rerun
        st.session_state[ATTEMPT_KEY] = {
            "scenario": scenario.name,
            "thread_id": info.thread_id if info else None,
            "checkpoint_id": turn.checkpoint_id,
            "question": params["question"],
            "error": turn.result.error,
        }
    else:
        st.session_state.pop(ATTEMPT_KEY, None)
        selected[scenario.name] = turn.thread_id if turn else None
    st.rerun()
