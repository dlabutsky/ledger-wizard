"""Local OpenTelemetry tracing for LedgerWizard (Checkpoint 13).

* **Off by default.** Until ``configure`` is called, every span is a no-op (``NoOpTracer``); nothing is exported and
  execution is unchanged. ``configure`` installs a *module-local* ``TracerProvider`` (never the global one, so no
  other library starts emitting spans into it) with a synchronous ``SimpleSpanProcessor`` and a local exporter:
  ``InMemorySpanExporter`` (tests) or ``JsonlSpanExporter`` (a local file). There is no collector, network exporter
  or cloud backend.
* **Conventions.** Span names and attributes follow the OpenTelemetry GenAI semantic conventions where they apply
  (``chat {model}``, ``invoke_agent {agent}``, ``execute_tool {tool}``, ``retrieval``; ``gen_ai.operation.name``,
  ``gen_ai.provider.name``, ``gen_ai.request.model``, ``gen_ai.usage.*``, ``gen_ai.conversation.id``,
  ``error.type``). Those conventions have status *Development* (``opentelemetry-semantic-conventions`` 0.66b2,
  OpenTelemetry Python 1.45.2) and may change. Project-specific facts use the ``ledgerwizard.`` prefix.
* **No content by default.** Attributes carry identifiers, counts, statuses, durations, token usage and cost
  estimates only: never prompts, questions, document text, model output, keys or headers. Full-content recordings
  stay in the separate, local evaluation reports and traces.
* **Failures.** An exporter failure is caught by the span processor and logged; it never changes a result. An
  exception inside a span is recorded as ``error.type`` (the exception class name) and re-raised unchanged.
* **Replay (13.1).** Inside ``replaying(recorded_generation)`` (RAG replay and parity, accounting replay) every span
  carries ``ledgerwizard.execution = replay`` and the recorded generation mode; model-call spans are named
  ``replay chat {model}`` (INTERNAL, provider ``ledgerwizard.replay``), and recorded token usage and cost go to
  ``ledgerwizard.recorded_usage.*`` / ``ledgerwizard.recorded_est_cost_usd`` instead of ``gen_ai.usage.*``: a
  replay makes no provider request and incurs nothing. The pipeline itself still receives the recorded mode, so
  its requests and results are unchanged.
"""

from __future__ import annotations

import contextvars
import functools
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Link, SpanContext, SpanKind, Status, StatusCode, TraceFlags

SERVICE_NAME = "ledgerwizard"
SEMCONV_NOTE = (
    "OpenTelemetry GenAI semantic conventions, status Development (opentelemetry-semantic-conventions "
    "0.66b2, OpenTelemetry Python 1.45.2)"
)
_provider: TracerProvider | None = None
_replay: contextvars.ContextVar[str | None] = contextvars.ContextVar("ledgerwizard_replay", default=None)
# attribute keys that would claim newly incurred usage or a provider request; renamed during a replay
_REPLAY_KEYS = {
    "gen_ai.usage.input_tokens": "ledgerwizard.recorded_usage.input_tokens",
    "gen_ai.usage.output_tokens": "ledgerwizard.recorded_usage.output_tokens",
    "ledgerwizard.est_cost_usd": "ledgerwizard.recorded_est_cost_usd",
    "ledgerwizard.generation": "ledgerwizard.recorded_generation",
}
_KINDS = {"internal": SpanKind.INTERNAL, "client": SpanKind.CLIENT}


class JsonlSpanExporter(SpanExporter):
    """Appends each finished span as one JSON line to a local file (no network)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Any) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps(span_record(s), ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def configure(exporter: SpanExporter) -> TracerProvider:
    """Install a local tracer provider for this module only and return it (replaces an earlier one)."""
    global _provider
    shutdown()
    _provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    _provider.add_span_processor(SimpleSpanProcessor(exporter))
    return _provider


def shutdown() -> None:
    global _provider
    if _provider is not None:
        _provider.shutdown()
    _provider = None


def enabled() -> bool:
    return _provider is not None


def tracer() -> trace.Tracer:
    return _provider.get_tracer("ledger_wizard") if _provider is not None else trace.NoOpTracer()


def _clean(attributes: dict[str, Any]) -> dict[str, Any]:
    """Only OpenTelemetry-compatible primitive values (and lists of them); None is dropped."""
    out: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = [str(v) for v in value]
        elif not isinstance(value, (bool, int, float, str)):
            value = str(value)
        out[key] = value
    return out


@contextmanager
def replaying(recorded_generation: str) -> Iterator[None]:
    """Mark everything traced inside as a replay of recorded responses (see the module docstring)."""
    token = _replay.set(recorded_generation)
    try:
        yield
    finally:
        _replay.reset(token)


def replay_generation() -> str | None:
    """The recorded generation mode while replaying, else None."""
    return _replay.get()


def set_attributes(span: Any, **attributes: Any) -> None:
    """Set attributes given as keyword arguments, with ``__`` standing for ``.`` (``gen_ai__usage__input_tokens``).
    During a replay, usage, cost and generation keys are renamed and the provider is ``ledgerwizard.replay``."""
    clean = _clean({k.replace("__", "."): v for k, v in attributes.items()})
    if _replay.get() is not None:
        clean = {
            _REPLAY_KEYS.get(k, k): ("ledgerwizard.replay" if k == "gen_ai.provider.name" else v)
            for k, v in clean.items()
        }
    span.set_attributes(clean)


@contextmanager
def span(name: str, kind: str = "internal", links: list[Link] | None = None, **attributes: Any) -> Iterator[Any]:
    """A span around a block. An exception sets ``error.type`` and an error status, then propagates unchanged."""
    with tracer().start_as_current_span(
        name, kind=_KINDS[kind], links=links or [], record_exception=False, set_status_on_exception=False
    ) as current:
        if _replay.get() is not None:
            attributes = {
                "ledgerwizard__execution": "replay",
                "ledgerwizard__recorded_generation": _replay.get(),
            } | attributes
        set_attributes(current, **attributes)
        try:
            yield current
        except BaseException as exc:
            current.set_attribute("error.type", type(exc).__name__)
            current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def instrument(name: str, kind: str = "internal", start: Any = None, end: Any = None) -> Any:
    """Decorator: run the function inside a span named ``name``. ``start(*args, **kwargs)`` and
    ``end(result, *args, **kwargs)`` return attributes (keyword style, see ``set_attributes``); an ``error_type``
    from ``end`` marks a failure the function returned instead of raising. When tracing is off the function runs
    directly, with no span and no attribute computation."""

    def decorate(fn: Any) -> Any:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return fn(*args, **kwargs)
            with span(name, kind, **(start(*args, **kwargs) if start else {})) as current:
                result = fn(*args, **kwargs)
                attributes = end(result, *args, **kwargs) if end else {}
                error_type = attributes.pop("error_type", None)
                set_attributes(current, **attributes)
                if error_type:
                    mark_error(current, error_type)
                return result

        return wrapper

    return decorate


def current_span() -> Any:
    return trace.get_current_span()


@contextmanager
def retrieval_span(transport: str, **attributes: Any) -> Iterator[Any]:
    """A ``retrieval`` span. For MCP it measures the host-side round trip (client call), not server-side work."""
    with span(
        "retrieval",
        "client" if transport != "local" else "internal",
        gen_ai__operation__name="retrieval",
        ledgerwizard__retrieval__transport=transport,
        ledgerwizard__timing_scope="host_side_round_trip" if transport != "local" else "in_process",
        **attributes,
    ) as current:
        yield current


def record_retrieval(current: Any, result: Any) -> None:
    set_attributes(
        current,
        ledgerwizard__retrieval__hits=len(result.hits),
        ledgerwizard__retrieval__candidates=result.candidates,
        ledgerwizard__retrieval__reranked=result.reranked,
        ledgerwizard__retrieval__notes=len(result.notes),
    )


def mark_error(current: Any, error_type: str) -> None:
    """Record a failure the code handled itself (e.g. a result with ``generation_failed``) on a span."""
    current.set_attribute("error.type", error_type)
    current.set_status(Status(StatusCode.ERROR, error_type))


def add_link(current: Any, ids: dict[str, str] | None, **attributes: Any) -> None:
    """Link an active span to an earlier operation's span (no-op without ids or when tracing is off)."""
    for lk in link(ids):
        current.add_link(lk.context, _clean({k.replace("__", "."): v for k, v in attributes.items()}))


def current_ids() -> dict[str, str] | None:
    """Trace and span id of the active span (hex), or None when tracing is off."""
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None
    return {"trace_id": format(ctx.trace_id, "032x"), "span_id": format(ctx.span_id, "016x")}


def link(ids: dict[str, str] | None) -> list[Link]:
    """A span link to an earlier operation (e.g. the paused turn a review decision continues), if known."""
    if not ids:
        return []
    return [
        Link(
            SpanContext(
                int(ids["trace_id"], 16),
                int(ids["span_id"], 16),
                is_remote=True,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
        )
    ]


@contextmanager
def chat_span(model: str, generation: str) -> Iterator[Any]:
    """A model-invocation span: ``chat {model}`` (CLIENT, GenAI attributes) for a live or stand-in call;
    ``replay chat {model}`` (INTERNAL, no ``gen_ai.operation.name``) while replaying recorded responses."""
    if _replay.get() is not None:
        with span(
            f"replay chat {model}",
            ledgerwizard__operation="replayed_chat",
            gen_ai__request__model=model,
            gen_ai__provider__name="ledgerwizard.replay",
        ) as s:
            yield s
        return
    provider = "anthropic" if generation == "live" else f"ledgerwizard.{generation}"
    with span(
        f"chat {model}",
        "client",
        gen_ai__operation__name="chat",
        gen_ai__provider__name=provider,
        gen_ai__request__model=model,
    ) as s:
        yield s


class TracedClient:
    """A ``ModelClient`` that wraps each ``create`` in a ``chat {model}`` CLIENT span (usage, finish reason,
    response model, ``error.type``). It changes nothing in the request or the response."""

    def __init__(self, inner: Any, generation: str):
        self.inner, self.generation, self.model = inner, generation, inner.model

    def create(self, **request: Any) -> Any:
        with chat_span(self.model, self.generation) as s:
            response = self.inner.create(**request)
            set_attributes(
                s,
                gen_ai__response__model=getattr(response, "model", None),
                gen_ai__response__finish_reasons=[response.stop_reason],
                gen_ai__usage__input_tokens=response.usage.input_tokens,
                gen_ai__usage__output_tokens=response.usage.output_tokens,
            )
            return response


def traced_client(client: Any, generation: str) -> Any:
    """Wrap a model client for tracing; unchanged when tracing is off. Live clients report provider
    ``anthropic``; scripted and mock clients ``ledgerwizard.<generation>``; replays see ``chat_span``."""
    if not enabled() or isinstance(client, TracedClient):
        return client
    return TracedClient(client, generation)


def span_record(s: ReadableSpan) -> dict[str, Any]:
    """A finished span as plain JSON (for the local file exporter, reports and the Streamlit timeline)."""
    ctx, parent = s.get_span_context(), s.parent
    return {
        "name": s.name,
        "trace_id": format(ctx.trace_id, "032x"),
        "span_id": format(ctx.span_id, "016x"),
        "parent_id": format(parent.span_id, "016x") if parent else None,
        "kind": s.kind.name.lower(),
        "start_ns": s.start_time,
        "end_ns": s.end_time,
        "duration_ms": round((s.end_time - s.start_time) / 1e6, 3) if s.end_time and s.start_time else None,
        "status": s.status.status_code.name.lower(),
        "attributes": dict(s.attributes or {}),
        "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
        "links": [
            {
                "trace_id": format(lk.context.trace_id, "032x"),
                "span_id": format(lk.context.span_id, "016x"),
                "attributes": dict(lk.attributes or {}),
            }
            for lk in s.links
        ],
    }


def load_spans(path: Path, errors: list[str] | None = None) -> list[dict[str, Any]]:
    """Spans saved by ``JsonlSpanExporter`` (empty when the file does not exist). With ``errors``, a malformed line
    (e.g. cut off by a killed process) is reported there and skipped instead of raising."""
    p = Path(path)
    if not p.is_file():
        return []
    spans = []
    for number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            spans.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if errors is None:
                raise
            errors.append(f"{p.name} line {number}: {exc.msg}")
    return spans


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
