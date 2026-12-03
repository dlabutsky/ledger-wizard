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
        return Message.model_validate({
            "id": f"msg_mock_{len(self.requests)}",
            "type": "message",
            "role": "assistant",
            "model": self.model,  # instance attribute: "scripted-mock" or the recorded model in a replay
            "content": r["content"],
            "stop_reason": r.get("stop_reason", "tool_use"),
            "stop_sequence": None,
            "usage": r.get("usage", {"input_tokens": 0, "output_tokens": 0}),
        })


class LiveClient:
    """Real Claude API calls. Used only when LEDGERWIZARD_MODE=live."""

    def __init__(self, settings: Settings, timeout_s: float | None = None, max_retries: int | None = None):
        """``timeout_s`` / ``max_retries`` override the SDK defaults when given (the RAG pipeline does; the
        accounting agent passes neither and keeps the SDK's defaults)."""
        import anthropic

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
        if s.thinking == "disabled":
            kwargs["thinking"] = {"type": "disabled"}
        if s.effort:
            kwargs["output_config"] = {"effort": s.effort}
        return self._client.messages.create(**kwargs)
