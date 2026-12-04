"""Integration: the MCP server and client over a genuine stdio subprocess (no in-memory shortcut).

The subprocess is ``tests/mcp_stdio_server.py``: the real ``build_server`` with FakeEmbedder vectors and an in-memory
index (no model download). The real model-backed server is covered by the opt-in smoke test.
"""

import json
import os
import sys
from pathlib import Path

import anthropic
import anyio
import pytest
from conftest import FakeEmbedder
from mcp import Client, StdioServerParameters
from qdrant_client import QdrantClient
from test_unit_agentic import Model, answer, search
from test_unit_rag import message

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.mcp_retrieval.client import McpRetrieval, _text
from ledger_wizard.mcp_retrieval.contract import READINESS_URI, SCENARIO_URI, TOOL_NAME, RetrievalConfig, SearchResult
from ledger_wizard.rag.evaluation import _behaviour, result_json
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings, retrieve
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration
HELPER = Path(__file__).parent / "mcp_stdio_server.py"


def params(scenario="a_normal", *flags, top_k=5):
    return StdioServerParameters(
        command=sys.executable,
        args=[str(HELPER), "--scenario", scenario, "--top-k", str(top_k), *flags],
        env={"PYTHONIOENCODING": "utf-8"},
    )


@pytest.fixture(autouse=True)
def no_api(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("no Anthropic client may be created in these tests")

    monkeypatch.setattr(anthropic, "Anthropic", refuse)


def expected(top_k=5):
    """What the host expects from the test launcher (fake embeddings, no reranker, in-memory index)."""
    return RetrievalConfig(
        mode="hybrid",
        top_k=top_k,
        candidates=10,
        rrf_k=60,
        reranker=None,
        embedding=FakeEmbedder(dim=1024).model_name,
        index="memory",
    )


def local(scenario_name, top_k=5):
    client, embedder = QdrantClient(":memory:"), FakeEmbedder(dim=1024)
    s = load_scenario(scenario_name)
    index_scenario(client, embedder, s, payload_index=False)
    return client, embedder, s


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_discovery_resources_structured_search_and_cleanup_over_stdio(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-reach-the-server")

    async def run():
        async with Client(params(), read_timeout_seconds=60) as c:
            assert c.protocol_version == "2026-07-28" and c.server_info.name == "ledgerwizard-retrieval"
            (tool,) = (await c.list_tools()).tools
            assert tool.name == TOOL_NAME and tool.annotations.read_only_hint is True
            assert (
                tool.input_schema["required"] == ["query"]
                and tool.input_schema["properties"]["query"]["maxLength"] == 500
            )
            assert set(tool.output_schema["properties"]) == set(SearchResult.model_fields)
            uris = {str(r.uri) for r in (await c.list_resources()).resources}
            assert {SCENARIO_URI, READINESS_URI} <= uris
            info = json.loads(_text((await c.read_resource(SCENARIO_URI)).contents))
            assert info["scenario"] == "a_normal" and "bank_statement" in info["doc_types"]
            assert json.loads(_text((await c.read_resource(READINESS_URI)).contents))["ready"] is True
            res = await c.call_tool(TOOL_NAME, {"query": "Contoso SI-0042", "doc_type": "bank_statement"})
            filtered = SearchResult.model_validate(res.structured_content)
            assert filtered.hits and {h.chunk.doc_type for h in filtered.hits} == {"bank_statement"}
            bad = await c.call_tool(TOOL_NAME, {"query": "x", "doc_type": "payroll"})
            assert bad.is_error and "unknown doc_type 'payroll'" in _text(bad.content)
            proc = json.loads(_text((await c.read_resource("test://process")).contents))
            return proc

    proc = anyio.run(run)
    assert proc["anthropic_key_in_env"] is False  # not forwarded to the subprocess
    assert not alive(proc["pid"])  # the client closed the server process


def test_mcp_results_equal_local_retrieval_on_identical_settings():
    client, embedder, s = local("a_normal")
    with McpRetrieval(params(), s, expected()) as backend:
        assert backend.preflight() == "" and backend.connection["protocol_version"] == "2026-07-28"
        for query, doc_type in [("invoice NW-118 total due", None), ("Contoso remittance", "remittance_advice")]:
            remote = backend.search(query, doc_type)
            here = retrieve(client, embedder, s, query, "hybrid", 5, 10, doc_type, None, 60)
            assert [(h.hit, h.rank, h.score, h.dense_rank, h.bm25_rank, h.rrf_score) for h in remote.hits] == [
                (h.hit, h.rank, h.score, h.dense_rank, h.bm25_rank, h.rrf_score) for h in here.hits
            ]
    assert [c["status"] for c in backend.calls] == ["ok", "ok"]


@pytest.mark.parametrize(
    "scenario, question, top_k, script",
    [
        ("a_normal", "What is the total due on invoice NW-118?", 5, "simple"),
        (
            "fb_cov_pro_q1_0080",
            "Which rent rolls are for Cedar Plaza, and what is the total rent across them?",
            1,
            "cedar",
        ),
    ],
)
def test_langgraph_behaves_the_same_with_local_and_mcp_retrieval(scenario, question, top_k, script):
    client, embedder, s = local(scenario)

    def responses():
        if script == "simple":
            return [
                message(search("invoice NW-118 total due")),
                message(answer("insufficient_evidence", "Scripted stand-in.")),
            ]
        return [
            message(
                search("Cedar Plaza rent roll", "rent_roll", id_="1"), search("Cedar Plaza total rent", None, id_="2")
            ),
            message(search("Property: Cedar Plaza Total Rent", "rent_roll")),
            message(answer("insufficient_evidence", "Scripted stand-in.")),
        ]

    common = dict(generation="live", settings=Settings())
    settings = RetrievalSettings(top_k=top_k, candidates=10)
    here = ask_langgraph(
        Retrieval(client, embedder, None, settings), s, question, model_client=Model(*responses()), **common
    )
    model = Model(*responses())
    with McpRetrieval(params(scenario, top_k=top_k), s, expected(top_k)) as backend:
        remote = ask_langgraph(
            Retrieval(None, None, None, settings), s, question, model_client=model, retrieval_backend=backend, **common
        )
    assert _behaviour(result_json(remote)) == _behaviour(result_json(here))  # trajectory, evidence, verdicts
    assert remote.retrieval_backend == "mcp (stdio)" and len(remote.backend_calls) == len(remote.searches)
    assert here.retrieval_backend == "local" and here.backend_calls == []


def test_a_stale_index_fails_preflight_before_any_model_call():
    _, _, s = local("a_normal")
    model = Model(message(answer()))
    with McpRetrieval(params("a_normal", "--stale"), s, expected()) as backend:
        r = ask_langgraph(
            Retrieval(None, None, None, RetrievalSettings(candidates=10)),
            s,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
        )
    assert (r.outcome, r.llm_calls, model.requests) == ("retrieval_failed", 0, [])
    assert r.error.startswith("retrieval preflight failed (MCP): StaleIndexError")


@pytest.mark.parametrize("flag, message_part", [("--exit-on-search", "MCP call failed"), ("--slow", "MCP call failed")])
def test_a_server_that_dies_or_hangs_ends_the_run_without_fallback(flag, message_part):
    _, _, s = local("a_normal")
    model = Model(message(search("NW-118")), message(answer()))
    with McpRetrieval(params("a_normal", flag), s, expected(), timeout_s=2.0) as backend:
        r = ask_langgraph(
            Retrieval(None, None, None, RetrievalSettings(candidates=10)),
            s,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
        )
    assert (r.outcome, r.termination, r.llm_calls) == ("retrieval_failed", "retrieval_failed", 1)
    assert message_part in r.error and r.backend_calls[0]["status"] == "transport error"
    assert r.context.sources == []  # nothing from a failed transport became evidence


def test_a_server_that_cannot_start_means_no_model_call():
    _, _, s = local("a_normal")
    model = Model(message(answer()))
    broken = StdioServerParameters(command=sys.executable, args=["-c", "import sys; sys.exit(7)"])
    with McpRetrieval(broken, s, expected(), timeout_s=5.0) as backend:
        r = ask_langgraph(
            Retrieval(None, None, None, RetrievalSettings(candidates=10)),
            s,
            "What is due?",
            model_client=model,
            retrieval_backend=backend,
            generation="live",
            settings=Settings(),
        )
    assert (r.outcome, r.llm_calls, model.requests) == ("retrieval_failed", 0, [])
    assert r.error.startswith("retrieval preflight failed (MCP)")


# ------------------------------------------------- no server process outlives a failure (review 11.1 F4)


def pid_after(tmp_path, *flags, timeout_s=3.0, question=True, config=None):
    """Run the launcher with the given failure switch through McpRetrieval and return its recorded process id."""
    pid_file = tmp_path / "server.pid"
    _, _, s = local("a_normal")
    model = Model(message(search("NW-118")), message(answer()))
    with McpRetrieval(
        params("a_normal", "--pid-file", str(pid_file), *flags), s, config or expected(), timeout_s=timeout_s
    ) as backend:
        if question:
            r = ask_langgraph(
                Retrieval(None, None, None, RetrievalSettings(top_k=(config or expected()).top_k, candidates=10)),
                s,
                "What is due?",
                model_client=model,
                retrieval_backend=backend,
                generation="live",
                settings=Settings(),
            )
            assert r.outcome == "retrieval_failed"
        else:
            assert backend.preflight().startswith("retrieval preflight failed (MCP): could not connect")
    return int(pid_file.read_text(encoding="utf-8"))


def test_no_server_process_remains_after_failed_discovery(tmp_path):
    assert not alive(pid_after(tmp_path, "--hang-on-start", question=False))


def test_no_server_process_remains_after_a_request_timeout(tmp_path):
    assert not alive(pid_after(tmp_path, "--slow", timeout_s=2.0))


@pytest.mark.parametrize(
    "flags, config",
    [
        (("--stale",), None),
        (
            (),
            RetrievalConfig(  # wrong expected top-k
                mode="hybrid",
                top_k=2,
                candidates=10,
                rrf_k=60,
                reranker=None,
                embedding=FakeEmbedder(dim=1024).model_name,
                index="memory",
            ),
        ),
    ],
)
def test_no_server_process_remains_after_a_failed_question_run(tmp_path, flags, config):
    assert not alive(pid_after(tmp_path, *flags, config=config))


def test_a_host_exception_inside_a_stdio_connection_propagates_and_the_server_ends(tmp_path):
    """Review 12.1 F9: a ConversationError raised by the host inside the MCP context stays a ConversationError."""
    from ledger_wizard.rag.conversation import StaleCheckpointError

    pid_file = tmp_path / "server.pid"
    _, _, s = local("a_normal")
    with pytest.raises(StaleCheckpointError) as raised:
        with McpRetrieval(params("a_normal", "--pid-file", str(pid_file)), s, expected()) as backend:
            assert backend.preflight() == ""
            raise StaleCheckpointError("stale action: the conversation has changed")
    assert type(raised.value) is StaleCheckpointError and "stale action" in str(raised.value)
    assert not alive(int(pid_file.read_text(encoding="utf-8")))
