"""Integration: LangGraph Agentic RAG through ChatAnthropic's *own* SDK transport, offline.

The request path is the live one (ChatAnthropic → Anthropic SDK client → the SDK's HTTP client, ``httpx2``); only
the network is replaced, by an ``httpx2.MockTransport`` inside the SDK's own ``DefaultHttpxClient``, installed where
ChatAnthropic creates its HTTP client. No real network request is made.
The scenario files, Qdrant (local mode) and fake embeddings are real project components.
"""

import json

import anthropic
import httpx2
import langchain_anthropic.chat_models as lc_chat_models
import pytest
from conftest import FakeEmbedder
from qdrant_client import QdrantClient

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.rag.agentic import AGENT_SYSTEM_PROMPT, RESULT_HEADER, TOOLS, parse_search_result, task_message
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings
from ledger_wizard.retrieval.store import index_scenario

pytestmark = pytest.mark.integration
QUESTION = "How much of invoice SI-0042 has been paid and how much is still outstanding?"
FAKE_KEY = "test-key-offline-not-a-secret"


def message(content, stop="tool_use", usage=(1424, 162)):
    return {
        "id": "msg_offline",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


@pytest.fixture
def sdk(monkeypatch):
    """Answers the SDK's HTTP requests from ``replies`` (functions of the request body); records every request."""
    calls, replies, built = [], [], {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        calls.append((request, body))
        status, payload = replies.pop(0)(body)
        return httpx2.Response(status, json=payload)

    def default_http_client(base_url, timeout=None, anthropic_proxy=None):
        built.update(base_url=base_url, timeout=timeout)
        return anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler), base_url=base_url, timeout=timeout)

    monkeypatch.setattr(lc_chat_models, "_get_default_httpx_client", default_http_client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    return calls, replies, built


@pytest.fixture
def scenario():
    client, embedder = QdrantClient(":memory:"), FakeEmbedder(dim=1024)
    s = load_scenario("a_normal")
    index_scenario(client, embedder, s, payload_index=False)
    yield client, embedder, s
    client.close()


def search_turn(body):
    return 200, message(
        [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search_documents",
                "input": {"query": "SI-0042", "doc_type": None},
                "caller": {"type": "direct"},
            }
        ]
    )


def answer_from_tool_result(body):
    """Cites the remittance advice from the excerpts this request delivered, as a model would."""
    result = body["messages"][-1]["content"][0]
    excerpt = next(e for e in parse_search_result(result["content"])["excerpts"] if e["doc_id"] == "D004")
    return 200, message(
        [
            {
                "type": "tool_use",
                "id": "toolu_2",
                "name": "submit_answer",
                "caller": {"type": "direct"},
                "input": {
                    "status": "answered",
                    "answer": "EUR 1,200.00 paid; EUR 1,800.00 outstanding.",
                    "citations": [{"chunk_id": excerpt["chunk_id"], "quote": "The remaining balance of EUR 1,800.00"}],
                },
            }
        ],
        usage=(2950, 120),
    )


def test_a_search_and_answer_run_through_chat_anthropics_own_sdk_transport(sdk, scenario):
    calls, replies, built = sdk
    replies += [search_turn, answer_from_tool_result]
    client, embedder, s = scenario
    r = ask_langgraph(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        s,
        QUESTION,
        generation="live",
        settings=Settings(),
    )

    assert (r.outcome, r.termination, r.verified, r.llm_calls) == ("answered", "submitted", True, 2)
    assert [c.doc_id for c in r.citations] == ["D004"] and r.undelivered == []
    assert "D004" in {src.doc_id for src in r.context.sources}  # cited evidence was delivered in request 2
    assert (r.generation.mode, r.generation.model, r.generation.input_tokens, r.generation.output_tokens) == (
        "live",
        "claude-haiku-5-5",
        1424 + 2950,
        162 + 120,
    )
    assert r.generation.stop_reason == "tool_use" and "stop tool_use" in r.events[1]["detail"]

    (first, body1), (second, body2) = calls
    assert first.method == "POST" and first.url.path == "/v1/messages" and built["timeout"] == 60.0
    assert first.extensions["timeout"] == {"connect": 60.0, "read": 60.0, "write": 60.0, "pool": 60.0}
    assert FAKE_KEY in first.headers["authorization"] and "anthropic-version" in first.headers  # sent, never logged
    assert first.headers["x-stainless-retry-count"] == "0"  # the 60 s timeout is on the client (extensions above)
    assert {k: body1[k] for k in ("model", "max_tokens", "thinking", "output_config")} == {
        "model": "claude-haiku-5-5",
        "max_tokens": 2048,
        "thinking": {"type": "disabled"},
        "output_config": {"effort": "low"},
    }
    assert body1["system"] == AGENT_SYSTEM_PROMPT and body1["tools"] == TOOLS and "stream" not in body1
    assert body1["messages"] == [
        {"role": "user", "content": task_message(QUESTION, sorted({d.doc_type for d in s.documents}))}
    ]
    assert body2["messages"][1] == {
        "role": "assistant",
        "content": [  # resent with the caller field it came with
            {
                "type": "tool_use",
                "name": "search_documents",
                "input": {"query": "SI-0042", "doc_type": None},
                "id": "toolu_1",
                "caller": {"type": "direct"},
            }
        ],
    }
    (tool_result,) = body2["messages"][2]["content"]
    assert (tool_result["tool_use_id"], tool_result["is_error"]) == ("toolu_1", False)
    assert tool_result["content"].startswith(RESULT_HEADER) and body2["tools"] == TOOLS


def test_no_automatic_retry_and_a_failed_call_ends_the_run(sdk, scenario):
    calls, replies, _ = sdk
    replies += [lambda body: (529, {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})] * 3
    client, embedder, s = scenario
    r = ask_langgraph(
        Retrieval(client, embedder, None, RetrievalSettings(candidates=10)),
        s,
        QUESTION,
        generation="live",
        settings=Settings(),
    )
    assert len(calls) == 1  # RAG_MAX_RETRIES = 0: one attempt, no retry
    assert (r.outcome, r.termination, r.llm_calls) == ("generation_failed", "api_error", 0)
    assert "overloaded" in r.error.lower() and FAKE_KEY not in r.error
