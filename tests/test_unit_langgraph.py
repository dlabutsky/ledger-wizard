"""Unit tests: the LangChain model layer and the LangGraph Agentic RAG graph.

Every scenario is run through the native loop and the graph with the same scripted responses, and their behaviour
(answer, status, citation verdicts, searches, evidence, termination, counts) must match. Retrieval is stubbed; the
model is a scripted transport behind ChatAnthropic. No API, no Qdrant, no LangSmith.
"""

from contextlib import contextmanager

import pytest
from conftest import retrieval_from
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from test_unit_agentic import INV, QUESTION, STMT, Model, answer, index, search, tool_results, use  # noqa: F401
from test_unit_agentic import run as native_run
from test_unit_rag import INVOICE, SCENARIO, message

from ledger_wizard.config import Settings
from ledger_wizard.rag import langgraph_agentic
from ledger_wizard.rag.agentic import (
    AGENT_SYSTEM_PROMPT,
    LAST_TURN,
    MIXED_TURN,
    NUDGE,
    TOOLS,
    AgentConfig,
    task_message,
)
from ledger_wizard.rag.evaluation import _behaviour, result_json
from ledger_wizard.rag.langchain_model import _Parsed, agent_chain, chat_model, inference_options, tool_message
from ledger_wizard.rag.langgraph_agentic import LangGraphResult, ask_langgraph, graph_dot, graph_mermaid
from ledger_wizard.retrieval.search import Retrieval
from ledger_wizard.retrieval.store import SearchHit

pytestmark = pytest.mark.unit
DOC_TYPES = ["bank_statement", "memo", "supplier_invoice"]


def graph(model, agent=AgentConfig(), **kw):
    return ask_langgraph(
        retrieval_from(kw, reranker="RERANKER"),
        SCENARIO,
        QUESTION,
        agent=agent,
        generation=kw.pop("generation", "live"),
        settings=Settings(),
        model_client=model,
        **kw,
    )


def both(*responses, agent=AgentConfig()):
    """Run the native loop and the graph on the same script; their behaviour must be identical."""
    native = native_run(Model(*responses), agent)
    model = Model(*responses)
    lg = graph(model, agent)
    assert _behaviour(result_json(lg)) == _behaviour(result_json(native))
    assert isinstance(lg, LangGraphResult) and lg.pipeline == "langgraph"
    return lg, model


def nodes(result):
    return [e["node"] for e in result.events]


# ------------------------------------------------------------------------- LangChain model layer


def test_settings_propagate_to_chat_anthropic():
    m = chat_model(Settings(rag_timeout_s=45.0, rag_max_retries=2))
    assert (m.model, m.max_tokens, m.default_request_timeout, m.max_retries) == ("claude-haiku-5-5", 2048, 45.0, 2)
    assert (m.thinking, m.effort) == ({"type": "disabled"}, "low") and chat_model(
        Settings(), max_retries=0
    ).max_retries == 0
    assert (
        m.expected_options
        == inference_options(Settings())
        == {
            "model": "claude-haiku-5-5",
            "max_tokens": 2048,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "low"},
        }
    )
    other = chat_model(Settings(thinking="adaptive", effort=""))
    assert (other.thinking, other.effort, inference_options(Settings(thinking="adaptive", effort=""))) == (
        None,
        None,
        {"model": "claude-haiku-5-5", "max_tokens": 2048},
    )
    sonnet = Settings(model="claude-sonnet-5-5", thinking="between_tools", effort="medium", max_tokens=512)
    assert chat_model(sonnet).thinking == {"type": "between_tools"} and inference_options(sonnet) == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 512,
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "medium"},
    }


def test_the_request_keeps_our_options_tools_and_system_prompt(monkeypatch):
    sent = []

    def fake_sdk_call(self, payload):  # ChatAnthropic's own transport (live), replaced at the SDK boundary
        sent.append(payload)
        return _Parsed(message(answer("insufficient_evidence", "Not stated.")))

    monkeypatch.setattr(ChatAnthropic, "_create", fake_sdk_call)
    ai = agent_chain(chat_model(Settings())).invoke({"messages": [HumanMessage("QUESTION:\nq")]})
    (payload,) = sent
    assert {k: payload[k] for k in ("model", "max_tokens", "thinking", "output_config")} == inference_options(
        Settings()
    )
    assert payload["tools"] == TOOLS and payload["system"] == AGENT_SYSTEM_PROMPT  # strict schemas unchanged
    assert payload["messages"] == [{"role": "user", "content": "QUESTION:\nq"}]
    assert ai.tool_calls[0]["name"] == "submit_answer" and ai.usage_metadata["input_tokens"] == 1200
    assert ai.response_metadata["stop_reason"] == "tool_use"


def test_a_changed_inference_option_fails_loudly():
    m = chat_model(Settings(), transport=Model(message(answer())))
    m.expected_options = inference_options(Settings()) | {"max_tokens": 4096}
    with pytest.raises(ValueError, match="request options changed by the framework"):
        agent_chain(m).invoke({"messages": [HumanMessage("q")]})


def test_tool_messages_carry_the_error_flag():
    assert (tool_message("t", "x", True).status, tool_message("t", "x", False).status) == ("error", "success")


def test_live_mode_without_a_client_uses_chat_anthropic_itself(index, monkeypatch):
    monkeypatch.setattr(
        ChatAnthropic, "_create", lambda self, payload: _Parsed(message(answer("insufficient_evidence", "Not stated.")))
    )
    r = ask_langgraph(Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, generation="live", settings=Settings())
    assert (r.outcome, r.generation.mode, r.generation.model) == ("insufficient_evidence", "live", "claude-haiku-5-5")


# ------------------------------------------------------------------------------------ the graph


def test_parallel_multi_search_run_matches_the_native_loop(index):
    index.results = {"NW-118": [INV], "Northwind payment": [STMT]}
    r, model = both(
        message(search("NW-118", id_="1"), search("Northwind payment", "bank_statement", id_="2")),
        message(answer(cites=[(INV.hit.chunk_id, "Total due: EUR 800.00"), (STMT.hit.chunk_id, "NW-118 -800.00")])),
    )
    assert (r.outcome, r.termination, r.verified, r.llm_calls, r.tool_calls) == ("answered", "submitted", True, 2, 3)
    assert model.requests[0]["tools"] == TOOLS and model.requests[0]["system"] == AGENT_SYSTEM_PROMPT
    assert model.requests[0]["messages"] == [{"role": "user", "content": task_message(QUESTION, DOC_TYPES)}]
    assert [b["is_error"] for b in tool_results(model.requests[1])] == [False, False]
    assert nodes(r) == [
        "check_limits",
        "call_model",
        "run_searches",
        "check_limits",
        "call_model",
        "accept_answer",
        "finalize",
    ]
    assert "#1 retrieved 'NW-118' (filter None): new ['S1']" in r.events[2]["detail"]
    assert {c.scenario for c in index.calls} == {"s1"}  # every search stays in the asked scenario


@pytest.mark.parametrize("order", ["search_first", "answer_first"])
def test_mixed_search_and_submit_turns_are_rejected(index, order):
    index.results = {"NW-118": [INV]}
    turn = [search("NW-118"), use("delete_entries", {}, "x"), answer(cites=[(INV.hit.chunk_id, "EUR 800.00")])]
    r, model = both(
        message(*(turn if order == "search_first" else turn[::-1])),
        message(answer(cites=[(INV.hit.chunk_id, "EUR 800.00")])),
    )
    assert index.calls == [] and r.context.sources == [] and not r.verified  # never delivered, so not citable
    assert [b["content"] for b in tool_results(model.requests[1])] == [MIXED_TURN] * 3
    assert "reject_mixed_turn" in nodes(r)


def test_unknown_tools_and_invalid_inputs_get_error_results(index):
    r, model = both(
        message(use("search_documents", {"query": "", "doc_type": None}, "1"), use("delete", {}, "2")),
        message(use("delete", {}, "3")),
        message(use("delete", {}, "4"), use("submit_answer", {"status": "maybe"}, "5")),
        message(answer("insufficient_evidence", "Not stated."), answer("answered", "EUR 1.00")),
    )
    assert r.answer.status == "insufficient_evidence" and r.tool_calls == 7
    assert [b["is_error"] for b in tool_results(model.requests[2])] == [True]  # unknown tool in a non-search turn
    assert "no search call (unknown tools only)" in r.events[5]["detail"]


def test_api_and_retrieval_failures(index):
    r, _ = both(TimeoutError("slow"))
    assert (r.outcome, r.termination) == ("generation_failed", "api_error")
    index.results = {"a": [INV], "b": RuntimeError("index out of date")}
    r, _ = both(message(search("a", id_="1"), search("b", id_="2"), search("c", id_="3")))
    assert (r.outcome, r.tool_calls, [s.label for s in r.undelivered]) == ("retrieval_failed", 2, ["S1"])
    assert r.context.sources == [] and nodes(r)[-2:] == ["run_searches", "finalize"]


def test_a_refusal_ends_the_graph_like_the_native_loop(index):
    """Audit C2: terminal, no nudge node, one model call in both pipelines."""
    r, model = both(message({"type": "text", "text": "I can't help with that."}, stop="refusal"), message(answer()))
    assert (r.outcome, r.termination, r.llm_calls, len(model.requests)) == ("generation_failed", "refusal", 1, 1)
    assert "nudge" not in nodes(r) and nodes(r)[-1] == "finalize"


@pytest.mark.parametrize("mode", ["adaptive", "between_tools"])
def test_the_graph_refuses_thinking_modes_before_any_call(index, mode):
    """Audit B4, as in the native loop: checked in ``make_deps``, so the stateless, conversation and multi-agent
    paths all refuse before a model is called."""
    model = Model(message(answer()))
    with pytest.raises(ValueError, match="not supported by the agentic pipelines"):
        ask_langgraph(
            Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, settings=Settings(thinking=mode), model_client=model
        )
    assert model.requests == []


def test_an_api_error_after_a_search_leaves_its_results_undelivered(index):
    index.results = {"a": [INV]}
    r, _ = both(message(search("a")), TimeoutError("slow"))
    assert r.searches[0].undelivered == ["S1"] and r.context.sources == []


def test_every_limit_ends_without_an_answer(index):
    index.results = {"a": [INV], "b": [STMT]}
    r, model = both(message(search("a")), message(search("b")), message(answer()), agent=AgentConfig(max_llm_calls=2))
    assert (r.outcome, r.termination, r.answer) == ("limit_reached", "max_llm_calls", None)
    assert model.requests[1]["messages"][-1]["content"][-1] == {"type": "text", "text": LAST_TURN}
    r, _ = both(message(search("a")), message(search("b")), message(answer()), agent=AgentConfig(token_budget=2000))
    assert (r.termination, [s.status for s in r.searches]) == ("token_budget", ["retrieved", "refused"])
    r, _ = both(message(search("a"), search("b"), search("c")), message(answer()), agent=AgentConfig(max_searches=2))
    assert [s.status for s in r.searches] == ["retrieved", "retrieved", "refused"]
    r, _ = both(message({"type": "text", "text": "partial"}, stop="max_tokens"))
    assert r.termination == "max_tokens"
    r, _ = both(
        message(search("a"), search("b")), message(answer()), agent=AgentConfig(context_budget=len(INVOICE) // 3 + 1)
    )
    assert r.searches[1].omitted_for_budget == [STMT.hit.chunk_id]  # cumulative evidence budget


def test_one_nudge_then_no_tool_call(index):
    text = {"type": "text", "text": "Let me think."}
    r, model = both(message(text, stop="end_turn"), message(text, stop="end_turn"))
    assert (r.termination, nodes(r)[-2:]) == ("no_tool_call", ["nudge", "finalize"])
    assert model.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}
    r, _ = both(message(text, stop="end_turn"), message(answer("insufficient_evidence", "Not stated.")))
    assert r.outcome == "insufficient_evidence"


def test_repeated_searches_and_foreign_citations(index):
    index.results = {"NW-118": [INV]}
    foreign = SearchHit(1.0, "another-scenario", "D001", "x", 0, 0, len(INVOICE), INVOICE, 9).chunk_id
    r, _ = both(
        message(search("NW-118")),
        message(search(" nw-118 ")),
        message(answer(cites=[(INV.hit.chunk_id, "EUR 800.00"), (foreign, "EUR 800.00")])),
    )
    assert [s.status for s in r.searches] == ["retrieved", "repeated"] and len(index.calls) == 2  # native + graph
    assert [c.verified for c in r.citations] == [True, False] and r.citation_state == "failed"


def test_the_recursion_limit_is_only_a_backstop(index):
    r = graph(Model(message(search("a")), message(search("b"))), recursion_limit=3)
    assert (r.termination, r.outcome, nodes(r)[-1]) == ("recursion_limit", "generation_failed", "recursion_limit")
    assert r.error == "generation failed: graph recursion limit 3 reached"


def test_mock_generation_runs_offline_through_chat_anthropic(index):
    index.results = {QUESTION: [INV]}
    r = ask_langgraph(Retrieval("qdrant", "embedder"), SCENARIO, QUESTION, settings=Settings())
    assert (r.outcome, r.generation.model, r.generation.est_cost_usd, r.llm_calls) == (
        "answered",
        "agentic-mock",
        0.0,
        3,
    )


def test_langsmith_tracing_is_switched_off(index, monkeypatch):
    seen = []

    @contextmanager
    def spy(**kwargs):
        seen.append(kwargs)
        yield

    monkeypatch.setattr(langgraph_agentic, "tracing_context", spy)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    graph(Model(message(answer("insufficient_evidence", "Not stated."))))
    assert seen == [{"enabled": False}]


def test_graph_views_are_generated_locally():
    mermaid = graph_mermaid()
    assert "check_limits" in mermaid and "call_model -.-> run_searches" in mermaid
    dot = graph_dot({"call_model"})
    assert '"call_model" [label="call_model", style="rounded,filled"' in dot
    assert '"__start__" -> "check_limits";' in dot and '"call_model" -> "nudge" [style=dashed];' in dot
    assert '"nudge" [label="nudge"];' in graph_dot()


# ------------------------------------------------------------- malformed tool calls (review F2)


def scripted_chain(monkeypatch, *replies):
    """Replace the LCEL chain with one that returns prepared AIMessages (LangChain-level malformed tool calls cannot
    come out of a non-streamed Anthropic response, so they are built directly)."""
    queue = list(replies)
    monkeypatch.setattr(langgraph_agentic, "agent_chain", lambda model: RunnableLambda(lambda inputs: queue.pop(0)))


def ai(tool_calls=(), invalid=(), usage=(10, 5)):
    return AIMessage(
        content="",
        tool_calls=list(tool_calls),
        invalid_tool_calls=list(invalid),
        usage_metadata={"input_tokens": usage[0], "output_tokens": usage[1], "total_tokens": sum(usage)},
        response_metadata={"stop_reason": "tool_use"},
    )


BROKEN = {
    "type": "invalid_tool_call",
    "name": "search_documents",
    "args": '{"query": ',
    "id": "t9",
    "error": "Unterminated string",
}


def test_malformed_tool_calls_end_the_run_as_a_generation_failure(index, monkeypatch):
    scripted_chain(monkeypatch, ai(invalid=[BROKEN]))
    r = graph(Model())
    assert (r.outcome, r.termination, r.answer) == ("generation_failed", "invalid_tool_call", None)
    assert r.error == "generation failed: malformed tool call(s): 'search_documents': Unterminated string"
    assert (r.llm_calls, r.generation.input_tokens, r.generation.output_tokens) == (1, 10, 5)  # usage still counted
    assert nodes(r) == ["check_limits", "call_model", "finalize"]  # not treated as a text-only turn (no nudge)


def test_the_valid_part_of_a_malformed_turn_is_not_executed(index, monkeypatch):
    index.results = {"a": [INV], "b": [STMT]}
    scripted_chain(
        monkeypatch,
        ai([{"name": "search_documents", "args": {"query": "a", "doc_type": None}, "id": "t1", "type": "tool_call"}]),
        ai(
            [{"name": "search_documents", "args": {"query": "b", "doc_type": None}, "id": "t2", "type": "tool_call"}],
            invalid=[BROKEN | {"name": None, "error": None}],
        ),
    )
    r = graph(Model())
    assert [c.query for c in index.calls] == ["a"] and [s.query for s in r.searches] == ["a"]
    assert [s.label for s in r.context.sources] == ["S1"] and r.undelivered == []  # call 2 carried S1: delivered
    assert (r.termination, r.llm_calls, r.generation.input_tokens) == ("invalid_tool_call", 2, 20)
    assert r.error.endswith("None: unparsable arguments")


# ------------------------------------------------------- request payload contract (review 10.3 F2)


@pytest.mark.parametrize(
    "extra", [{"temperature": 0.0}, {"metadata": {"user_id": "u"}}, {"tool_choice": {"type": "any"}}, {"stop": ["END"]}]
)
def test_unexpected_request_options_are_refused_on_both_transports(monkeypatch, extra):
    sent = []
    monkeypatch.setattr(ChatAnthropic, "_create", lambda self, payload: sent.append(payload))  # SDK path
    transport = Model(message(answer()))  # project ModelClient path
    for model in (chat_model(Settings()), chat_model(Settings(), transport=transport)):
        payload = model._get_request_payload([HumanMessage("q")], tools=TOOLS, **extra)  # what ChatAnthropic builds
        assert set(payload) - set(inference_options(Settings())) - {"system", "messages", "tools"}  # an extra field
        with pytest.raises(ValueError, match="unexpected request option"):
            model._create(payload)
    assert sent == [] and transport.requests == []  # refused before either transport sent anything
    with pytest.raises(ValueError, match="unexpected request option"):  # also through the public API
        chat_model(Settings(), transport=transport).bind_tools(TOOLS, strict=True, temperature=0.0).invoke("q")


def test_the_supported_payload_still_passes(monkeypatch):
    sent = []
    monkeypatch.setattr(
        ChatAnthropic, "_create", lambda self, payload: sent.append(sorted(payload)) or _Parsed(message(answer()))
    )
    agent_chain(chat_model(Settings())).invoke({"messages": [HumanMessage("q")]})
    assert sent == [["max_tokens", "messages", "model", "output_config", "system", "thinking", "tools"]]


# -------------------------------------------------------------- retrieval preflight (review 10.3 F5)


@pytest.mark.parametrize(
    "error",
    [
        LookupError("scenario 's1' is not indexed"),
        RuntimeError("connection refused"),
        ValueError("require 1 <= top_k <= candidates <= 100"),
    ],
)
def test_a_failed_preflight_makes_no_model_call_on_either_pipeline(index, monkeypatch, error):
    from ledger_wizard.rag import agentic

    def fail(*args):
        raise error

    monkeypatch.setattr(agentic, "preflight", fail)
    for pipeline in (native_run, graph):
        model = Model(message(answer()))
        r = pipeline(model, AgentConfig())
        assert (r.outcome, r.termination, r.llm_calls, model.requests, r.searches) == (
            "retrieval_failed",
            "retrieval_failed",
            0,
            [],
            [],
        )
        assert r.error == f"retrieval preflight failed: {type(error).__name__}: {error}" and r.retrieval is None
    assert graph(Model()).events == []  # the graph was not started


def test_the_preflight_checks_the_configured_retrieval(index):
    graph(Model(message(answer("insufficient_evidence", "Not stated."))), top_k=3, candidates=7)
    ((client, embedder, scenario, mode, top_k, candidates, rrf_k, chunking, collection),) = index.preflight
    assert (client, scenario.name, mode, top_k, candidates, rrf_k) == ("qdrant", "s1", "hybrid", 3, 7, 60)
