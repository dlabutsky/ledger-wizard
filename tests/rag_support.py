"""Test doubles for the RAG pipelines: a small scenario with ranked hits, scripted model responses and clients,
stubbed-retrieval fixtures (``retrieval``, ``index``) and one runner per pipeline."""

import json
from types import SimpleNamespace

import pytest
from anthropic.types import Message
from conftest import retrieval_from

from ledger_wizard.config import Settings
from ledger_wizard.rag import agentic, pipeline
from ledger_wizard.rag.agentic import AgentConfig, ask_agentic
from ledger_wizard.rag.langgraph_agentic import ask_langgraph
from ledger_wizard.rag.multi_agent import MultiAgentLimits, ask_multi_agent, review_response
from ledger_wizard.retrieval.search import RankedHit, RetrievalResult
from ledger_wizard.retrieval.store import SearchHit

INVOICE = "NORTHWIND IT SERVICES\nInvoice No: NW-118\nTotal due: EUR 800.00\nPayment terms: 30 days net.\n"


STATEMENT = "BANK STATEMENT\n2026-03-20 TRX-55012 Transfer to Northwind NW-118 -800.00\nClosing balance: 10,400.00\n"


LONG = "".join(f"row {i:02d}: EUR {i:02d},000.00 balance\n" for i in range(10))  # 10 x 30 = 300 chars


def doc(doc_id, text, doc_type="memo"):
    return SimpleNamespace(doc_id=doc_id, text=text, doc_type=doc_type)


SCENARIO = SimpleNamespace(
    name="s1",
    documents=[doc("D001", INVOICE, "supplier_invoice"), doc("D003", STATEMENT, "bank_statement"), doc("D009", LONG)],
)


def ranked(doc_id, start, end, rank, chunk=0, score=1.0):
    text = next(d.text for d in SCENARIO.documents if d.doc_id == doc_id)[start:end]
    hit = SearchHit(score, "s1", doc_id, "memo" if doc_id == "D009" else "x", chunk, start, end, text, 9)
    return RankedHit(hit, rank=rank, score=score)


def message(*content, stop="tool_use"):
    return Message.model_validate(
        {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": "x",
            "content": list(content),
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": 1200, "output_tokens": 80},
        }
    )


def tool(input_, name="submit_answer"):
    return {"type": "tool_use", "id": "t", "name": name, "input": input_}


@pytest.fixture
def retrieval(monkeypatch):
    env = SimpleNamespace(
        hits=[ranked("D001", 0, len(INVOICE), 1), ranked("D003", 0, len(STATEMENT), 2)], error=None, calls=[]
    )

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        env.calls.append((scenario.name, query, mode, top_k, candidates, doc_type, reranker, rrf_k))
        if env.error:
            raise env.error
        return RetrievalResult(mode, reranker is not None, env.hits, len(env.hits), {"retrieval": 3.0, "total": 3.0})

    monkeypatch.setattr(pipeline, "retrieve", fake_retrieve)
    return env


def ask_standard(**kw):
    return pipeline.ask(retrieval_from(kw), SCENARIO, kw.pop("question", "What is the total due on NW-118?"), **kw)


QUESTION = "What is due on invoice NW-118, and was it paid?"


INV = ranked("D001", 0, len(INVOICE), 1)


STMT = ranked("D003", 0, len(STATEMENT), 1)


def use(name, input_, id_="t"):
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def search(query, doc_type=None, id_="s"):
    return use("search_documents", {"query": query, "doc_type": doc_type}, id_)


def answer(status="answered", text="EUR 800.00", cites=()):
    return use(
        "submit_answer",
        {"status": status, "answer": text, "citations": [{"chunk_id": c, "quote": q} for c, q in cites]},
        "a",
    )


class Model:
    """Scripted model: returns (or raises) the given responses in order and records each request."""

    model = "fake-model"

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def create(self, *, system, messages, tools):
        self.requests.append(json.loads(json.dumps({"system": system, "messages": messages, "tools": tools})))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def index(monkeypatch):
    env = SimpleNamespace(results={}, calls=[])

    def fake_retrieve(
        client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k, chunking, collection
    ):
        env.calls.append(
            SimpleNamespace(
                scenario=scenario.name,
                query=query,
                doc_type=doc_type,
                mode=mode,
                top_k=top_k,
                candidates=candidates,
                reranker=reranker,
            )
        )
        r = env.results.get(query, [])
        if isinstance(r, Exception):
            raise r
        return RetrievalResult(mode, reranker is not None, r, len(r), {"retrieval": 1.0, "total": 1.0})

    monkeypatch.setattr(agentic, "retrieve", fake_retrieve)
    monkeypatch.setattr(agentic, "preflight", lambda *a, **k: env.preflight.append(a))  # no index in unit tests
    env.preflight = []
    return env


def run_agentic(model, agent=AgentConfig(), scenario=SCENARIO, question=QUESTION, **kw):
    return ask_agentic(
        retrieval_from(kw, reranker="RERANKER"),
        scenario,
        question,
        agent=agent,
        generation=kw.pop("generation", "live"),
        settings=Settings(),
        model_client=model,
        **kw,
    )


def tool_results(request):
    """The tool_result blocks of the last user message of a recorded request."""
    return [b for b in request["messages"][-1]["content"] if b["type"] == "tool_result"]


def run_langgraph(model, agent=AgentConfig(), **kw):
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


CITE_INV = [(INV.hit.chunk_id, "Total due: EUR 800.00")]


def rv(decision="accept", **kw):
    return message(*review_response(decision, kw.pop("explanation", "ok"), **kw)["content"])


def run_multi_agent(model, limits=MultiAgentLimits(), **kw):
    return ask_multi_agent(
        retrieval_from(kw, reranker="RERANKER"),
        SCENARIO,
        QUESTION,
        limits=limits,
        generation=kw.pop("generation", "live"),
        settings=Settings(),
        model_client=model,
        **kw,
    )
