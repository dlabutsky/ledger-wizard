"""The single pipeline dispatch (``rag.dispatch.answer``): routing and option mapping, with the pipelines stubbed."""

import pytest

from ledger_wizard.rag import dispatch, langgraph_agentic, multi_agent
from ledger_wizard.rag.agentic import AgentConfig
from ledger_wizard.rag.multi_agent import MultiAgentLimits
from ledger_wizard.retrieval.search import Retrieval

pytestmark = pytest.mark.unit
RETRIEVAL = Retrieval("qdrant", "embedder")
AGENT = AgentConfig(max_llm_calls=3, max_searches=2, token_budget=9000, context_budget=1500)


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def stub(name):
        return lambda *args, **kw: seen.append((name, args, kw)) or name

    monkeypatch.setattr(dispatch, "ask", stub("standard"))
    monkeypatch.setattr(dispatch, "ask_agentic", stub("agentic"))
    monkeypatch.setattr(langgraph_agentic, "ask_langgraph", stub("langgraph"))
    monkeypatch.setattr(multi_agent, "ask_multi_agent", stub("multi_agent"))
    return seen


@pytest.mark.parametrize(
    "pipeline, options",
    [
        ("standard", {"context_budget": 1500}),
        ("agentic", {"agent": AGENT}),
        ("langgraph", {"agent": AGENT, "retrieval_backend": None}),
        ("multi_agent", {"limits": MultiAgentLimits(3, 2, 9000, 1500)}),
    ],
)
def test_each_pipeline_gets_the_shared_options_and_its_own(calls, pipeline, options):
    out = dispatch.answer(
        pipeline, RETRIEVAL, "SC", "Q?", agent=AGENT, generation="live", settings="S", model_client="M"
    )
    ((name, args, kw),) = calls
    assert (out, name, args) == (pipeline, pipeline, (RETRIEVAL, "SC", "Q?"))
    assert kw == {"generation": "live", "settings": "S", "model_client": "M"} | options


def test_a_retrieval_backend_goes_to_langgraph_only(calls):
    dispatch.answer("langgraph", RETRIEVAL, "SC", "Q?", retrieval_backend="MCP")
    assert calls[0][2]["retrieval_backend"] == "MCP"
    for pipeline in ("standard", "agentic", "multi_agent"):
        with pytest.raises(ValueError, match="LangGraph pipeline only"):
            dispatch.answer(pipeline, RETRIEVAL, "SC", "Q?", retrieval_backend="MCP")
    assert len(calls) == 1  # refused before any pipeline ran


def test_an_unknown_pipeline_is_refused(calls):
    with pytest.raises(ValueError, match="unknown pipeline 'graph'; expected one of standard, agentic, langgraph"):
        dispatch.answer("graph", RETRIEVAL, "SC", "Q?")
    assert calls == [] and dispatch.PIPELINES == ("standard", "agentic", "langgraph", "multi_agent")
