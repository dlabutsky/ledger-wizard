"""Model clients. The only module that imports the Anthropic SDK.

Both clients expose ``create(system=..., messages=..., tools=...) -> Message``,
so the agent loop is identical in mock and live mode.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from anthropic.types import Message

from ledger_wizard.config import Settings

THINKING_MODES = ("disabled", "adaptive", "between_tools")


def thinking_param(mode: str) -> dict[str, str] | None:
    """The request's ``thinking`` field for a ``THINKING`` setting, sent exactly as configured (never substituted):

    * ``disabled`` -> ``{"type": "disabled"}`` (the project default; accepted by Claude Haiku 5.5 at effort ``high``
      or below);
    * ``between_tools`` -> ``{"type": "between_tools"}``: the thinking-off setting of Claude Sonnet 5.5, which rejects
      ``disabled`` with a 400 (effort ``high`` or below; other models reject ``between_tools``);
    * ``adaptive`` -> omitted, so the model uses its adaptive default.

    Any other value is refused before a request is built. The agentic RAG pipelines (native, LangGraph, conversation
    and multi-agent) resend assistant turns and accept only ``disabled`` (``rag.agentic.thinking_error``)."""
    if mode not in THINKING_MODES:
        raise ValueError(f"unknown THINKING setting {mode!r}; expected one of {', '.join(THINKING_MODES)}")
    return None if mode == "adaptive" else {"type": mode}


class ModelClient(Protocol):
    """What the accounting agent loop and the RAG pipeline need from a model: one ``create`` call."""

    model: str

    def create(self, *, system: str, messages: list, tools: list) -> Any: ...


class ScriptedClient:
    """Mock model: returns pre-written responses in order.

    It does not read the conversation, so it cannot react to tool results; it only
    exercises the loop, the tools and validation feedback. It is NOT evidence of
    model reasoning quality.
    """

    def __init__(self, responses: list[dict[str, Any]], model: str = "scripted-mock"):
        self._responses = list(responses)
        self.model = model  # a replay reports the recorded model
        self.requests: list[dict[str, Any]] = []

    @classmethod
    def from_file(cls, path: Path) -> ScriptedClient:
        return cls(json.loads(path.read_text(encoding="utf-8"))["responses"])

    def create(self, **request: Any) -> Message:
        # Snapshot: the loop keeps appending to the same messages list.
        self.requests.append({**request, "messages": list(request.get("messages", []))})
        if not self._responses:
            raise RuntimeError("mock script exhausted")
        r = self._responses.pop(0)
        return Message.model_validate(
            {
                "id": f"msg_mock_{len(self.requests)}",
                "type": "message",
                "role": "assistant",
                "model": self.model,  # instance attribute: "scripted-mock" or the recorded model in a replay
                "content": r["content"],
                "stop_reason": r.get("stop_reason", "tool_use"),
                "stop_sequence": None,
                "usage": r.get("usage", {"input_tokens": 0, "output_tokens": 0}),
            }
        )


class LiveClient:
    """Real Claude API calls. Used only when LEDGERWIZARD_MODE=live."""

    def __init__(self, settings: Settings, timeout_s: float | None = None, max_retries: int | None = None):
        """``timeout_s`` / ``max_retries`` override the SDK defaults when given (the RAG pipeline does; the
        accounting agent passes neither and keeps the SDK's defaults)."""
        import anthropic

        thinking_param(settings.thinking)  # an unknown THINKING value is refused before any client is built
        options: dict[str, Any] = {}
        if timeout_s is not None:
            options["timeout"] = timeout_s
        if max_retries is not None:
            options["max_retries"] = max_retries
        self._client = anthropic.Anthropic(**options)
        self.max_retries = getattr(self._client, "max_retries", None)  # the SDK's effective retry setting
        self.settings = settings
        self.model = settings.model

    def create(self, *, system: str, messages: list, tools: list) -> Message:
        s = self.settings
        kwargs: dict[str, Any] = {
            "model": s.model,
            "max_tokens": s.max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
        }
        thinking = thinking_param(s.thinking)
        if thinking:
            kwargs["thinking"] = thinking
        if s.effort:
            kwargs["output_config"] = {"effort": s.effort}
        return self._client.messages.create(**kwargs)
