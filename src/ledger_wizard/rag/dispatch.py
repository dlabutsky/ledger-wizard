"""One question through one RAG pipeline: the single dispatch shared by the evaluation runner, the app and the MCP CLI.

The four pipelines keep their own implementations; this module only chooses one and maps the shared options onto it.
The LangGraph and multi-agent pipelines are imported when chosen, so Standard and native agentic runs never load
LangChain or LangGraph. Conversation threads (``conversation.ask_in_thread``) stay a separate, explicit path: their
persistence and human review differ from a single question.
"""

from __future__ import annotations

from typing import Any

from ledger_wizard.agent.llm import ModelClient
from ledger_wizard.config import Settings
from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.agentic import AgentConfig, ask_agentic
from ledger_wizard.rag.pipeline import Generation, RagResult, ask
from ledger_wizard.retrieval.search import Retrieval

PIPELINES = ("standard", "agentic", "langgraph", "multi_agent")


def answer(
    pipeline: str,
    retrieval: Retrieval,
    scenario: Scenario,
    question: str,
    *,
    agent: AgentConfig = AgentConfig(),
    generation: Generation = "mock",
    settings: Settings | None = None,
    model_client: ModelClient | None = None,
    retrieval_backend: Any = None,
) -> RagResult:
    """Answer ``question`` with ``pipeline``. ``agent`` carries the evidence budget for every pipeline and the call,
    search and token limits of the agentic ones (shared by both roles in the multi-agent workflow).
    ``retrieval_backend`` (e.g. an MCP client) replaces local retrieval and is supported by LangGraph only."""
    if retrieval_backend is not None and pipeline != "langgraph":
        raise ValueError("a retrieval backend (e.g. MCP) is supported for the LangGraph pipeline only")
    common = {"generation": generation, "settings": settings, "model_client": model_client}
    if pipeline == "standard":
        return ask(retrieval, scenario, question, context_budget=agent.context_budget, **common)
    if pipeline == "agentic":
        return ask_agentic(retrieval, scenario, question, agent=agent, **common)
    if pipeline == "langgraph":
        from ledger_wizard.rag.langgraph_agentic import ask_langgraph

        return ask_langgraph(retrieval, scenario, question, agent=agent, retrieval_backend=retrieval_backend, **common)
    if pipeline == "multi_agent":
        from ledger_wizard.rag.multi_agent import MultiAgentLimits, ask_multi_agent

        limits = MultiAgentLimits(agent.max_llm_calls, agent.max_searches, agent.token_budget, agent.context_budget)
        return ask_multi_agent(retrieval, scenario, question, limits=limits, **common)
    raise ValueError(f"unknown pipeline {pipeline!r}; expected one of {', '.join(PIPELINES)}")
