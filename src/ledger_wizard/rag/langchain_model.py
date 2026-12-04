"""LangChain model layer for the LangGraph pipeline: ``ChatAnthropic``, message types, strict tool binding, LCEL.

What LangChain does here, and what it does not:

* ``ChatAnthropic`` turns LangChain messages (``SystemMessage``, ``HumanMessage``, ``AIMessage``, ``ToolMessage``)
  into an Anthropic Messages request and the response back into an ``AIMessage`` with ``tool_calls``,
  ``usage_metadata`` and ``response_metadata`` (stop reason, model).
* ``bind_tools(TOOLS, strict=True)`` attaches our existing ``search_documents`` and ``submit_answer`` schemas; they
  reach the request unchanged (verified in tests).
* The inference options are the project's: Haiku from ``Settings``, thinking disabled, effort low (``output_config``),
  ``max_tokens``, the RAG timeout and no automatic retries in evaluation. ``ProjectChatAnthropic`` checks every
  request against them, so a framework change that dropped or altered one would fail loudly instead of silently,
  and it refuses any other payload field (e.g. ``temperature``, ``metadata``), which one transport would send and
  the other drop.
* The HTTP step (``_create``) can be handed to a project ``ModelClient``: the offline stand-in, a recorded-response
  replay, or a recorder. Without one, ChatAnthropic's own Anthropic client sends the request (live).
* Adapter dependency: ``_create`` is a non-public ChatAnthropic method. Overriding it ties this adapter to the
  installed ``langchain-anthropic`` implementation; the locked versions and the adapter tests (including an
  SDK-level transport test) detect a breaking change but do not remove the dependency.

Known request differences from the native loop: a resent ``tool_use`` block carries the ``caller`` field the API
returned (``{"type": "direct"}``); key order inside blocks differs. Message order and content are otherwise the same
(consecutive tool results and a trailing text block merge into one user turn, as in the native request).
"""

from __future__ import annotations

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable

from ledger_wizard.agent.llm import ModelClient, thinking_param
from ledger_wizard.config import Settings
from ledger_wizard.rag.agentic import AGENT_SYSTEM_PROMPT, TOOLS

PAYLOAD_PARTS = ("system", "messages", "tools")


def inference_options(settings: Settings) -> dict[str, Any]:
    """The request fields besides system, messages and tools, exactly as the native ``LiveClient`` sends them."""
    options: dict[str, Any] = {"model": settings.model, "max_tokens": settings.max_tokens}
    thinking = thinking_param(settings.thinking)
    if thinking:
        options["thinking"] = thinking
    if settings.effort:
        options["output_config"] = {"effort": settings.effort}
    return options


class _Parsed:
    """Stands in for the SDK's raw-response wrapper, which ChatAnthropic unwraps with ``parse()``."""

    def __init__(self, message: Any):
        self._message = message

    def parse(self) -> Any:
        return self._message


class ProjectChatAnthropic(ChatAnthropic):
    """``ChatAnthropic`` with two project additions: every request is checked against the expected inference
    options, and the transport can be a project ``ModelClient`` (offline, replay, recording)."""

    transport: Any = None  # a ModelClient; None = ChatAnthropic's own Anthropic client (live)
    expected_options: dict[str, Any] = {}

    def _create(self, payload: dict) -> Any:
        sent = {k: payload.get(k) for k in self.expected_options}
        if sent != self.expected_options:
            raise ValueError(f"request options changed by the framework: sent {sent}, expected {self.expected_options}")
        # Payload contract: exactly our options plus system, messages and tools. Anything else (temperature,
        # metadata, tool_choice, stop_sequences, ...) would reach the API on ChatAnthropic's own transport but be
        # dropped by a project ModelClient, so the two paths could behave differently: refuse it on both.
        unexpected = sorted(payload.keys() - self.expected_options.keys() - set(PAYLOAD_PARTS))
        if unexpected:
            raise ValueError(f"unexpected request option(s) {unexpected}: not part of the supported request")
        if self.transport is None:
            return super()._create(payload)
        return _Parsed(self.transport.create(**{k: payload.get(k) for k in PAYLOAD_PARTS}))


def chat_model(
    settings: Settings, transport: ModelClient | None = None, max_retries: int | None = None
) -> ProjectChatAnthropic:
    """ChatAnthropic configured from the project settings (``max_retries`` defaults to ``RAG_MAX_RETRIES``)."""
    return ProjectChatAnthropic(
        model=settings.model,
        max_tokens=settings.max_tokens,
        timeout=settings.rag_timeout_s,
        max_retries=settings.rag_max_retries if max_retries is None else max_retries,
        thinking=thinking_param(settings.thinking),
        effort=settings.effort or None,
        transport=transport,
        expected_options=inference_options(settings),
    )


def agent_chain(model: ChatAnthropic) -> Runnable:
    """LCEL composition: a prompt template (the unchanged system prompt + the conversation) piped into the model
    with our strict tools bound. ``agent_chain(model).invoke({"messages": [...]})`` returns an ``AIMessage``."""
    prompt = ChatPromptTemplate.from_messages([SystemMessage(AGENT_SYSTEM_PROMPT), MessagesPlaceholder("messages")])
    return prompt | model.bind_tools(TOOLS, strict=True)


def tool_message(tool_call_id: str, content: str, is_error: bool) -> ToolMessage:
    """A tool result; ``status="error"`` becomes ``is_error: true`` in the Anthropic request."""
    return ToolMessage(content, tool_call_id=tool_call_id, status="error" if is_error else "success")
