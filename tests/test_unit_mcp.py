"""Unit tests: the LedgerWizard MCP server and client, connected in memory through the SDK's real protocol layer
(``Client(server)``). Retrieval and the index checks are stubbed; no subprocess, Qdrant or model."""

import json
import runpy
from types import SimpleNamespace
from typing import Annotated

import anyio
import pytest
from conftest import make_documents
from mcp import Client, MCPError
from mcp.server import MCPServer
from pydantic import BaseModel, Field
from test_unit_agentic import Model, answer, search
from test_unit_rag import message

from ledger_wizard.config import Settings
from ledger_wizard.mcp_retrieval import cli, server
from ledger_wizard.mcp_retrieval import client as mcp_client
from ledger_wizard.mcp_retrieval.client import (
    NO_TERMS_TOOL_ERROR,
    McpContractError,
    McpRetrieval,
    _text,
    expected_config,
    server_parameters,
)
from ledger_wizard.mcp_retrieval.contract import (
    NO_SEARCHABLE_TERMS,
    READINESS_URI,
    SCENARIO_URI,
    TOOL_NAME,
    Readiness,
    RetrievalConfig,
    SearchResult,
)
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.retrieval.embedding import MODEL_NAME
from ledger_wizard.retrieval.lexical import NoSearchableTermsError
from ledger_wizard.retrieval.rerank import RERANK_MODEL
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import IncompatibleIndexError, SearchHit, StaleIndexError

pytestmark = pytest.mark.unit
DOCS = make_documents()
SC = SimpleNamespace(name="unit", title="Unit scenario", documents=DOCS)
CONFIG = RetrievalConfig(
    mode="hybrid", top_k=3, candidates=10, rrf_k=60, reranker=None, embedding="fake", index="memory"
)


def hit(i, rank, scenario="unit", text=None):
    d = DOCS[i]
    return RankedHit(
        SearchHit(0.5, scenario, d.doc_id, d.doc_type, 0, 0, len(d.text), d.text if text is None else text, 9),
        rank=rank,
        score=1.0 / rank,
        dense_rank=rank,
        dense_score=0.5,
        rrf_score=0.03,
    )


@pytest.fixture
def env(monkeypatch):
    env = SimpleNamespace(calls=[], hits=[hit(0, 1), hit(2, 2)], error=None, not_ready=None)

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        env.calls.append(SimpleNamespace(scenario=scenario.name, query=query, doc_type=doc_type, top_k=top_k))
        if env.error:
            raise env.error
        hits = [h for h in env.hits if doc_type is None or h.hit.doc_type == doc_type]
        return RetrievalResult(mode, False, hits, len(hits), {"retrieval": 1.0}, ["a note"])

    def fake_preflight(*args):
        if env.not_ready:
            raise env.not_ready

    monkeypatch.setattr(server, "retrieve", fake_retrieve)
    monkeypatch.setattr(server, "preflight", fake_preflight)
    env.server = server.build_server(server.Services(SC, CONFIG, "qdrant", SimpleNamespace(model_name="fake"), None))
    return env


def run_config(config):
    """The run settings a host derives from the retrieval configuration it expects (what it reports in results)."""
    return dict(
        mode=config.mode, top_k=config.top_k, candidates=config.candidates, rrf_k=config.rrf_k, reranker=config.reranker
    )


def run(coro_fn, *args):
    return anyio.run(coro_fn, *args)


# ------------------------------------------------------------------------------------------------ server


def test_discovery_negotiates_the_protocol_and_publishes_typed_schemas(env):
    async def go():
        async with Client(env.server) as c:
            tools, resources = (await c.list_tools()).tools, (await c.list_resources()).resources
            return c.protocol_version, c.server_info, tools, resources, (await c.list_prompts()).prompts

    version, info, (tool,), resources, prompts = run(go)
    assert version == "2026-07-28" and info.name == "ledgerwizard-retrieval" and prompts == []
    assert tool.name == TOOL_NAME and tool.annotations.read_only_hint and tool.annotations.open_world_hint is False
    assert tool.input_schema["required"] == ["query"] and set(tool.input_schema["properties"]) == {"query", "doc_type"}
    assert set(tool.output_schema["properties"]) == set(SearchResult.model_fields)
    assert {(str(r.uri), r.mime_type) for r in resources} == {
        (SCENARIO_URI, "application/json"),
        (READINESS_URI, "application/json"),
    }


def call(env, arguments):
    async def go():
        async with Client(env.server) as c:
            return await c.call_tool(TOOL_NAME, arguments)

    return run(go)


def test_search_returns_structured_results_for_the_bound_scenario_only(env):
    res = call(env, {"query": "total due", "scenario": "another", "top_k": 99})  # extras cannot change anything
    r = SearchResult.model_validate(res.structured_content)
    assert not res.is_error and (r.scenario, r.config, r.notes) == ("unit", CONFIG, ["a note"])
    assert [(h.chunk.doc_id, h.chunk.char_start, h.chunk.char_end, h.chunk.text, h.rank) for h in r.hits] == [
        (DOCS[0].doc_id, 0, len(DOCS[0].text), DOCS[0].text, 1),
        (DOCS[2].doc_id, 0, len(DOCS[2].text), DOCS[2].text, 2),
    ]
    assert [(c.scenario, c.top_k) for c in env.calls] == [("unit", 3)]  # the server's own configuration
    filtered = SearchResult.model_validate(call(env, {"query": "x", "doc_type": "bank_statement"}).structured_content)
    assert {h.chunk.doc_type for h in filtered.hits} == {"bank_statement"}


@pytest.mark.parametrize(
    "arguments, message_part",
    [
        ({"query": ""}, "at least 1 character"),
        ({"query": "   "}, "query is empty"),
        ({"query": "x" * 501}, "at most 500 characters"),
        ({"query": "x", "doc_type": "payroll"}, "unknown doc_type"),
    ],
)
def test_invalid_inputs_are_tool_errors_and_never_reach_retrieval(env, arguments, message_part):
    res = call(env, arguments)
    assert res.is_error and message_part in _text(res.content) and env.calls == []


@pytest.mark.parametrize(
    "error, message_part",
    [
        (NoSearchableTermsError("query has no searchable terms"), "no searchable terms"),
        (StaleIndexError("D001 changed since indexing"), "retrieval failed: StaleIndexError"),
    ],
)
def test_retrieval_failures_are_tool_errors(env, error, message_part):
    env.error = error
    res = call(env, {"query": "x"})
    assert res.is_error and message_part in _text(res.content) and res.structured_content is None


def test_a_hit_from_another_scenario_is_never_returned(env):
    env.hits = [hit(0, 1, scenario="other")]
    res = call(env, {"query": "x"})
    assert res.is_error and "scenario isolation violated" in _text(res.content)


def test_resources_describe_the_scenario_and_readiness_without_document_text(env):
    async def read(uri):
        async with Client(env.server) as c:
            return json.loads(_text((await c.read_resource(uri)).contents))

    info = run(read, SCENARIO_URI)
    assert (info["scenario"], info["doc_types"], info["config"]) == (
        "unit",
        sorted({d.doc_type for d in DOCS}),
        CONFIG.model_dump(),
    )
    assert info["documents"][0] == {
        "doc_id": DOCS[0].doc_id,
        "doc_type": DOCS[0].doc_type,
        "filename": DOCS[0].filename,
    }
    assert run(read, READINESS_URI) == {"ready": True, "scenario": "unit", "detail": "ready"}
    env.not_ready = IncompatibleIndexError("vector size 384, expected 1024")
    assert run(read, READINESS_URI)["detail"] == "IncompatibleIndexError: vector size 384, expected 1024"

    async def read_unknown():
        async with Client(env.server) as c:
            try:
                await c.read_resource("file:///etc/passwd")
            except MCPError as exc:  # a protocol error: there is no such resource
                return str(exc)

    assert run(read_unknown) == "Unknown resource: file:///etc/passwd"  # only the two declared URIs exist


class MetadataOnly:
    """Stands in for BgeEmbedder: usable as metadata (class attributes); instantiating it means loading the model."""

    model_name, dim = "bge", 384

    def __init__(self):
        raise AssertionError("the embedding model must not be loaded")


def services(monkeypatch, argv, embedding_cached, reranker_cached):
    loaded = {}
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(server, "load_scenario", lambda name: SimpleNamespace(name=name, documents=DOCS))
    monkeypatch.setattr(server, "is_model_cached", lambda: embedding_cached)
    monkeypatch.setattr(server, "is_reranker_cached", lambda: reranker_cached)
    monkeypatch.setattr(
        server,
        "BgeEmbedder",
        MetadataOnly if not embedding_cached else type("Bge", (), {"model_name": "bge", "dim": 384}),
    )
    monkeypatch.setattr(server, "CrossEncoderReranker", lambda: SimpleNamespace(model_name="ms-marco"))
    monkeypatch.setattr(server, "QdrantClient", lambda *a, **k: loaded.setdefault("qdrant", (a, k)))
    monkeypatch.setattr(server, "index_scenario", lambda c, e, s, payload_index: loaded.setdefault("indexed", s.name))
    return server.load_services(server.parse_args(["--scenario", "a", *argv])), loaded


@pytest.mark.parametrize(
    "argv, embedding_cached, reranker_cached, missing",
    [
        ([], False, True, "embedding model"),  # hybrid needs the embedding model
        (["--mode", "bm25", "--no-rerank"], False, True, "embedding model"),  # building an in-memory index needs it too
        (["--mode", "dense", "--index", "qdrant", "--no-rerank"], False, True, "embedding model"),
        (["--mode", "bm25", "--index", "qdrant"], True, False, "reranker model"),
        ([], False, False, "embedding model, reranker model"),
    ],
)
def test_a_missing_required_model_stops_the_server_without_a_download(
    monkeypatch, argv, embedding_cached, reranker_cached, missing
):
    with pytest.raises(SystemExit, match=f"not in the local model cache: {missing}; this server never downloads"):
        services(monkeypatch, argv, embedding_cached, reranker_cached)
    assert server.os.environ["HF_HUB_OFFLINE"] == "1"  # set before any model code could run


def test_bm25_over_an_existing_index_needs_no_embedding_model(monkeypatch):
    s, loaded = services(
        monkeypatch,
        ["--mode", "bm25", "--no-rerank", "--index", "qdrant", "--qdrant-url", "http://127.0.0.1:7000"],
        embedding_cached=False,
        reranker_cached=False,
    )
    assert s.embedder is MetadataOnly and s.reranker is None  # metadata only, nothing loaded
    assert (s.config.embedding, s.config.reranker, s.config.index, loaded) == (
        "bge",
        None,
        "qdrant",
        {"qdrant": ((), {"url": "http://127.0.0.1:7000", "timeout": 30})},
    )


def test_an_in_memory_index_loads_the_models_and_indexes_once(monkeypatch):
    s, loaded = services(monkeypatch, [], embedding_cached=True, reranker_cached=True)
    assert (s.config.reranker, s.config.embedding, s.config.index, loaded) == (
        "ms-marco",
        "bge",
        "memory",
        {"qdrant": ((":memory:",), {}), "indexed": "a"},
    )
    with pytest.raises(ValueError, match="require 1 <= top_k"):
        server.load_services(server.parse_args(["--scenario", "a", "--top-k", "30"]))


@pytest.mark.parametrize(
    "mode, rerank, index, embedding_cached, reranker_cached, missing",
    [
        ("bm25", False, "qdrant", False, False, []),
        ("bm25", False, "memory", False, False, ["embedding model"]),
        ("hybrid", True, "qdrant", True, False, ["reranker model"]),
        ("dense", False, "qdrant", True, False, []),
    ],
)
def test_missing_models_match_what_the_configuration_needs(
    monkeypatch, mode, rerank, index, embedding_cached, reranker_cached, missing
):
    monkeypatch.setattr(server, "is_model_cached", lambda: embedding_cached)
    monkeypatch.setattr(server, "is_reranker_cached", lambda: reranker_cached)
    assert server.missing_models(mode, rerank, index) == missing


def test_main_serves_over_stdio(monkeypatch):
    ran = []
    monkeypatch.setattr(server, "load_services", lambda args: args.scenario)
    monkeypatch.setattr(
        server, "build_server", lambda s: SimpleNamespace(run=lambda transport: ran.append((s, transport)))
    )
    server.main(["--scenario", "a_normal"])
    assert ran == [("a_normal", "stdio")]


# ------------------------------------------------------------------------------------------------ client


def test_client_preflight_search_and_conversion(env):
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        assert backend.preflight() == "" and backend.connection == {
            "protocol_version": "2026-07-28",
            "server": "ledgerwizard-retrieval",
        }
        r = backend.search("total due", None)
    assert [(h.hit, h.rank, h.score, h.dense_rank, h.rrf_score) for h in r.hits] == [
        (h.hit, h.rank, h.score, h.dense_rank, h.rrf_score) for h in env.hits
    ]
    assert (r.mode, r.reranked, r.candidates, r.notes) == ("hybrid", False, 2, ["a note"])
    assert backend.calls[0] | {"ms": 0} == {
        "tool": TOOL_NAME,
        "query": "total due",
        "doc_type": None,
        "status": "ok",
        "hits": [h.hit.chunk_id for h in env.hits],
        "ms": 0,
    }


class LooseResult(BaseModel):
    """The same top-level field names as SearchResult, with incompatible types inside."""

    scenario: str
    query: str
    doc_type: str | None
    config: dict
    reranked: bool
    candidates: int
    hits: list[str]
    notes: list[str]
    timings_ms: dict[str, float]


def tool_server(**schema):
    """An MCP server whose search_documents tool has an incompatible contract."""
    mcp = MCPServer("impostor")
    if schema.get("input"):  # right parameter names, wrong type and no length limit

        @mcp.tool(name=TOOL_NAME)
        def wrong_input(query: int, doc_type: str | None = None) -> SearchResult: ...
    elif schema.get("output"):

        @mcp.tool(name=TOOL_NAME)
        def wrong_output(
            query: Annotated[str, Field(min_length=1, max_length=500)], doc_type: str | None = None
        ) -> LooseResult: ...

    return mcp


@pytest.mark.parametrize(
    "target, scenario, expected",
    [
        (object(), SC, "could not connect"),
        (tool_server(), SC, "has no 'search_documents' tool"),
        (tool_server(input=True), SC, "incompatible input schema"),
        (tool_server(output=True), SC, "incompatible output schema"),
        (None, SimpleNamespace(name="other", documents=DOCS), "server is bound to 'unit', not 'other'"),
        (None, SimpleNamespace(name="unit", documents=DOCS[:1]), "other document types than the scenario has"),
    ],
)
def test_preflight_rejects_unusable_servers(env, target, scenario, expected):
    with McpRetrieval(env.server if target is None else target, scenario, CONFIG) as backend:
        error = backend.preflight()
    assert error.startswith("retrieval preflight failed (MCP)") and expected in error


def test_preflight_reports_server_side_readiness(env):
    env.not_ready = StaleIndexError("index for 'unit' is out of date")
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        assert backend.preflight() == (
            "retrieval preflight failed (MCP): StaleIndexError: index for 'unit' is out of date"
        )


def test_tool_errors_map_to_the_local_semantics(env):
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        env.error = NoSearchableTermsError("query has no searchable terms")
        with pytest.raises(NoSearchableTermsError):  # a property of the query, as in local retrieval
            backend.search("???", None)
        env.error = StaleIndexError("D001 changed")
        with pytest.raises(RuntimeError, match="MCP tool error: .*StaleIndexError"):
            backend.search("x", None)
        env.error = RuntimeError(NO_SEARCHABLE_TERMS)  # an infrastructure error that merely contains the wording
        with pytest.raises(
            RuntimeError, match="MCP tool error: Error executing tool search_documents: retrieval failed"
        ) as caught:
            backend.search("x", None)
        assert not isinstance(caught.value, NoSearchableTermsError)
        env.error, env.hits = None, []  # an empty, successful search is neither
        assert backend.search("nothing matches", None).hits == []
    assert [c["status"] for c in backend.calls] == ["tool error"] * 3 + ["ok"]
    assert NO_TERMS_TOOL_ERROR == f"Error executing tool search_documents: {NO_SEARCHABLE_TERMS}"


def test_a_slow_server_times_out_as_a_transport_error():
    slow = MCPServer("slow")

    @slow.tool(name=TOOL_NAME)
    async def hang(query: str, doc_type: str | None = None) -> SearchResult:
        await anyio.sleep(5)

    with McpRetrieval(slow, SC, CONFIG, timeout_s=0.2) as backend:
        with pytest.raises(RuntimeError, match="MCP call failed"):
            backend.search("x", None)
    assert backend.calls[0]["status"] == "transport error"


def test_a_tampered_chunk_is_rejected_before_it_can_become_evidence(env):
    env.hits = [hit(0, 1, text="Total due: EUR 9,999.00")]  # not the document text at these offsets
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        with pytest.raises(McpContractError, match="text does not match the document"):
            backend.search("x", None)
    assert backend.calls[0]["status"] == "rejected"


def structured(**changes):
    base = SearchResult(
        scenario="unit",
        query="q",
        doc_type=None,
        config=CONFIG,
        reranked=False,
        candidates=1,
        hits=[],
        notes=[],
        timings_ms={},
    ).model_dump()
    good = {
        "chunk": {
            "scenario_id": "unit",
            "doc_id": DOCS[0].doc_id,
            "doc_type": DOCS[0].doc_type,
            "chunk_index": 0,
            "chunk_id": hit(0, 1).hit.chunk_id,
            "char_start": 0,
            "char_end": len(DOCS[0].text),
            "text": DOCS[0].text,
            "token_count": 9,
            "retriever_score": 0.5,
        },
        "rank": 1,
        "score": 1.0,
    }
    base["hits"] = [good]
    for key, value in changes.items():
        if key.startswith("chunk_"):
            good["chunk"][key[6:]] = value
        else:
            base[key] = value
    return base


@pytest.mark.parametrize(
    "payload, doc_type, message_part",
    [
        (None, None, "no structured result"),
        ({"scenario": "unit"}, None, "validation error"),
        (structured(scenario="other"), None, "another scenario"),
        (structured(), "bank_statement", "another scenario"),
        (structured(config=CONFIG.model_copy(update={"top_k": 2}).model_dump()), None, "another configuration: top_k"),
        (structured(hits=[]) | {"hits": [structured()["hits"][0] | {"rank": 2}]}, None, "ranks are not 1..n"),
        (structured(chunk_scenario_id="other"), None, "outside the configured scenario"),
        (structured(chunk_doc_id="D999"), None, "outside the configured scenario"),
        (structured(chunk_doc_type="memo"), None, "does not match the document type"),
        (structured(chunk_chunk_index=4), None, "inconsistent identity"),
        (structured(chunk_char_end=10_000), None, "text does not match"),
        (structured(chunk_chunk_index=-1), None, "greater than or equal to 0"),
        (structured(chunk_token_count=0), None, "greater than or equal to 1"),
        (structured(hits=[]) | {"hits": [structured()["hits"][0] | {"score": float("nan")}]}, None, "finite number"),
        (structured(timings_ms={"retrieval": float("inf")}), None, "finite number"),
        (structured(config=CONFIG.model_dump() | {"mode": "semantic"}), None, "Input should be 'dense', 'bm25' or"),
        (structured(config=CONFIG.model_dump() | {"top_k": 20}), None, "top_k must not exceed candidates"),
        (structured(reranked=True), None, "reported reranking does not match"),
        (
            structured(candidates=2) | {"hits": [structured()["hits"][0], structured()["hits"][0] | {"rank": 2}]},
            None,
            "the same chunk is returned more than once",
        ),
    ],
)
def test_malformed_or_out_of_scope_results_are_rejected(env, payload, doc_type, message_part):
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        backend.preflight()  # also records the server's configuration
        with pytest.raises((McpContractError, ValueError), match=message_part):
            backend._validate(payload, "q", doc_type)


def test_doc_type_filter_is_checked_on_the_result(env):
    payload = structured(doc_type="bank_statement")
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        with pytest.raises(McpContractError, match="does not match the document type"):
            backend._validate(payload, "q", "bank_statement")


def test_server_parameters_are_a_fixed_argument_list_without_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.delenv("LEDGERWIZARD_MODEL_CACHE", raising=False)
    p = server_parameters("a_normal", expected_config(top_k=1, rerank=False, index="qdrant"), "http://127.0.0.1:6333")
    assert p.args == [
        "-m",
        "ledger_wizard.mcp_retrieval",
        "serve",
        "--scenario",
        "a_normal",
        "--mode",
        "hybrid",
        "--top-k",
        "1",
        "--candidates",
        "20",
        "--rrf-k",
        "60",
        "--index",
        "qdrant",
        "--no-rerank",
        "--qdrant-url",
        "http://127.0.0.1:6333",
    ]
    assert p.env == {"PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}  # no API key, nothing else inherited
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", "D:/models")
    assert server_parameters("a_normal", expected_config()).env["LEDGERWIZARD_MODEL_CACHE"] == "D:/models"
    assert expected_config() == RetrievalConfig(
        mode="hybrid", top_k=5, candidates=20, rrf_k=60, reranker=RERANK_MODEL, embedding=MODEL_NAME, index="memory"
    )


# ---------------------------------------------------------------------------------- agent integration


def test_langgraph_routes_searches_through_mcp_and_records_them(env):
    model = Model(message(search("total due")), message(answer("insufficient_evidence", "Not stated.")))
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        r = ask_langgraph(
            None,
            None,
            SC,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
            **run_config(CONFIG),
        )
    assert (r.retrieval_backend, [c["query"] for c in r.backend_calls]) == ("mcp (stdio)", ["total due"])
    assert [s.doc_id for s in r.context.sources] == [DOCS[0].doc_id, DOCS[2].doc_id] and r.llm_calls == 2


def test_a_failed_mcp_preflight_means_no_model_call(env):
    env.not_ready = StaleIndexError("out of date")
    model = Model(message(answer()))
    with McpRetrieval(env.server, SC, CONFIG) as backend:
        r = ask_langgraph(
            None,
            None,
            SC,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
            **run_config(CONFIG),
        )
    assert (r.outcome, r.llm_calls, model.requests, r.retrieval_backend) == ("retrieval_failed", 0, [], "mcp (stdio)")


# -------------------------------------------------------------------------------------------------- CLI


def test_demo_walks_through_discovery_resources_and_calls(env):
    lines = []
    assert run(cli.demo, env.server, "total due", None, lines.append) == 0
    text = "\n".join(lines)
    assert "connected: protocol 2026-07-28" in text and "tool 'search_documents' (read-only hint: True)" in text
    assert f"read {READINESS_URI}" in text and "#1 D001" in text and "tool-level error example: is_error=True" in text
    env.error = StaleIndexError("out of date")
    assert run(cli.demo, env.server, "x", None, lines.append) == 1 and "tool error:" in lines[-1]


def test_cli_dispatch(env, monkeypatch, capsys):
    served = []
    monkeypatch.setattr(cli.server, "main", served.append)
    assert cli.main(["serve", "--scenario", "a"]) == 0 and served == [["--scenario", "a"]]
    monkeypatch.setattr(cli, "server_parameters", lambda *a, **k: env.server)
    monkeypatch.setattr(cli, "expected_config", lambda **k: CONFIG)  # what the CLI expects of this test server
    monkeypatch.setattr(cli, "load_scenario", lambda name: SC)
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda c: Settings()))
    assert cli.main(["demo", "--scenario", "unit", "--query", "total due"]) == 0
    assert "disconnected" in capsys.readouterr().out
    assert cli.main(["ask", "--scenario", "unit", "--question", "Total due?", "--no-rerank"]) == 0
    out = capsys.readouterr().out
    assert "backend mcp (stdio)" in out and "MCP search_documents('Total due?'" in out and "outcome answered" in out
    env.not_ready = StaleIndexError("out of date")
    assert cli.main(["ask", "--scenario", "unit", "--question", "Total due?"]) == 1
    assert "answer: retrieval preflight failed (MCP)" in capsys.readouterr().out


def test_module_entry_point(monkeypatch):
    monkeypatch.setattr(cli, "main", lambda: 0)
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("ledger_wizard.mcp_retrieval", run_name="__main__")
    assert stop.value.code == 0


# ---------------------------------------------- the host's expected configuration (review 11.1 F1)


@pytest.mark.parametrize(
    "field, value",
    [
        ("mode", "dense"),
        ("top_k", 2),
        ("candidates", 11),
        ("rrf_k", 30),
        ("reranker", RERANK_MODEL),
        ("embedding", MODEL_NAME),
        ("index", "qdrant"),
    ],
)
def test_any_configuration_mismatch_fails_preflight_with_no_model_call(env, field, value):
    intended = CONFIG.model_copy(update={field: value})
    model = Model(message(answer()))
    with McpRetrieval(env.server, SC, intended) as backend:  # the host runs (and expects) ``intended``
        r = ask_langgraph(
            None,
            None,
            SC,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
            **run_config(intended),
        )
    assert (r.outcome, r.llm_calls, model.requests) == ("retrieval_failed", 0, [])
    assert f"configuration mismatch: {field}: server {getattr(CONFIG, field)!r}, expected {value!r}" in r.error


def test_readiness_for_another_scenario_fails_preflight(monkeypatch):
    monkeypatch.setattr(server, "preflight", lambda *a: None)
    monkeypatch.setattr(server, "Readiness", lambda **kw: Readiness(**(kw | {"scenario": "other"})))
    impostor = server.build_server(server.Services(SC, CONFIG, "qdrant", SimpleNamespace(model_name="fake"), None))
    with McpRetrieval(impostor, SC, CONFIG) as backend:
        assert backend.preflight() == (
            "retrieval preflight failed (MCP): McpContractError: readiness is reported for 'other', not 'unit'"
        )


def test_an_interrupted_connection_closes_the_portal_and_propagates(monkeypatch):
    closed = []
    real_portal = mcp_client.start_blocking_portal

    class Portal:
        def __enter__(self):
            self.cm = real_portal()
            return self.cm.__enter__()

        def __exit__(self, *exc):
            closed.append(True)
            return self.cm.__exit__(*exc)

    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(mcp_client, "start_blocking_portal", Portal)
    monkeypatch.setattr(mcp_client, "Client", interrupt)
    with pytest.raises(KeyboardInterrupt):
        with McpRetrieval(object(), SC, CONFIG):
            pass
    assert closed == [True]


# ------------------------------------------------- host exceptions and cleanup failures (review 12.1 F9)


class HostError(Exception):
    pass


def test_a_host_exception_inside_the_connection_propagates_unchanged(env):
    with pytest.raises(HostError) as raised:
        with McpRetrieval(env.server, SC, CONFIG) as backend:
            assert backend.preflight() == ""
            raise HostError("refused by the host")
    assert type(raised.value) is HostError and not getattr(raised.value, "__notes__", None)  # not an ExceptionGroup


class FailingClose:
    def __init__(self, error):
        self.error = error

    def __exit__(self, *exc):
        raise self.error


def test_a_cleanup_failure_is_never_lost_and_never_hides_the_host_error(env):
    backend = McpRetrieval(env.server, SC, CONFIG).__enter__()
    backend._client_cm.__exit__(None, None, None)  # really close the session, then simulate a failing close
    backend._client_cm = FailingClose(RuntimeError("pipe broken"))
    host = HostError("refused by the host")
    backend.__exit__(HostError, host, None)  # the host error keeps propagating; the cleanup failure is attached
    assert host.__notes__ == ["MCP cleanup also failed: RuntimeError: pipe broken"]
    backend = McpRetrieval(env.server, SC, CONFIG).__enter__()
    backend._client_cm.__exit__(None, None, None)
    group = ExceptionGroup("two failures", [RuntimeError("a"), OSError("b")])
    backend._client_cm = FailingClose(group)
    with pytest.raises(ExceptionGroup) as raised:  # without a host error, the cleanup failure is raised as it is
        backend.__exit__(None, None, None)
    assert raised.value is group and len(raised.value.exceptions) == 2
