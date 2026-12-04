"""Scripted demonstrations of the multi-agent workflow (Checkpoint 14). They demonstrate orchestration (routing,
the revision limit, the citation gate, malformed output and the shared budget), not model intelligence or answer
quality: the researcher is a deterministic stand-in (``MockResearcher``; ``QuotingResearcher`` for the acceptance
demonstration) and the reviewer's responses are written in advance. Retrieval is real (the scenario's local index)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.rag.agentic import parse_search_result
from ledger_wizard.rag.generation import TOOL_NAME
from ledger_wizard.rag.multi_agent import MockResearcher, MultiAgentLimits, RoleClient, review_response

NW118 = "What is the total due on invoice NW-118?"
SI0042 = "How much of invoice SI-0042 has been paid and how much is still outstanding?"
BM552 = "Does the amount paid for invoice BM-552 match the invoice total?"


class CorruptingResearcher(MockResearcher):
    """``MockResearcher`` whose submitted quotes are altered, so the deterministic citation check fails."""

    def create(self, *, system: str, messages: list, tools: list) -> Any:
        response = super().create(system=system, messages=messages, tools=tools)
        blocks = [b.model_dump() for b in response.content]
        for b in blocks:
            if b["type"] == "tool_use" and b["name"] == TOOL_NAME:
                for c in b["input"]["citations"]:
                    c["quote"] = "paraphrased: " + c["quote"]
        return ScriptedClient([{"content": blocks, "stop_reason": response.stop_reason}], model=self.model).create(
            system=system, messages=messages, tools=tools
        )


class QuotingResearcher(MockResearcher):
    """Scripted researcher: after its first search, it answers with the value of the first excerpt line that starts
    with ``marker`` and cites that line verbatim; otherwise it behaves like ``MockResearcher``. A fixed rule, not
    understanding: it shows a real answer passing the workflow, nothing about answer quality."""

    def __init__(self, marker: str):
        super().__init__()
        self.marker = marker

    def create(self, *, system: str, messages: list, tools: list) -> Any:
        excerpts = [
            e
            for m in messages
            if isinstance(m["content"], list)
            for b in m["content"]
            if b["type"] == "tool_result"
            for e in (parse_search_result(str(b["content"])) or {}).get("excerpts", [])
        ]
        found = next(
            (
                (e["chunk_id"], line.strip())
                for e in excerpts
                for line in e["text"].splitlines()
                if line.strip().startswith(self.marker)
            ),
            None,
        )
        if found is None:
            return super().create(system=system, messages=messages, tools=tools)
        chunk_id, line = found
        value = line.removeprefix(self.marker).strip()
        answer = {
            "status": "answered",
            "answer": f"{value} (scripted answer: the value of the quoted line '{line}')",
            "citations": [{"chunk_id": chunk_id, "quote": line}],
        }
        return ScriptedClient(
            [{"content": [{"type": "tool_use", "id": "scripted_answer", "name": TOOL_NAME, "input": answer}]}],
            model=self.model,
        ).create(system=system, messages=messages, tools=tools)


MALFORMED = {"content": [{"type": "text", "text": "Looks fine to me."}], "stop_reason": "end_turn"}


@dataclass(frozen=True)
class Demo:
    key: str
    title: str
    scenario: str
    question: str
    reviews: list[dict[str, Any]]  # the reviewer's scripted responses, in order
    expected: str  # the workflow termination the script leads to
    top_k: int = 5
    corrupt_citations: bool = False
    quote_line: str = ""  # answer by quoting the excerpt line starting with this marker (QuotingResearcher)
    limits: MultiAgentLimits = field(default_factory=MultiAgentLimits)

    def client(self) -> RoleClient:
        researcher = (
            CorruptingResearcher()
            if self.corrupt_citations
            else QuotingResearcher(self.quote_line)
            if self.quote_line
            else MockResearcher()
        )
        return RoleClient(
            researcher, ScriptedClient(list(self.reviews), model="scripted-reviewer"), model="scripted-demo"
        )


DEMOS = [
    Demo(
        "accept",
        "Accepted without revision",
        "a_normal",
        NW118,
        [review_response("accept", "Scripted: the total due is quoted from the invoice.")],
        "accepted",
        quote_line="Total due:",
    ),
    Demo(
        "revise_then_accept",
        "Missing evidence found by the reviewer, then a successful revision",
        "a_normal",
        SI0042,
        [
            review_response(
                "revise",
                "Scripted: the bank statement line for the payment is missing.",
                missing=["bank statement SI-0042 payment received"],
                feedback="Find the bank statement line for the SI-0042 payment.",
            ),
            review_response("accept", "Scripted: the revision adds the bank statement evidence."),
        ],
        "accepted_after_revision",
        top_k=1,
    ),
    Demo(
        "hold_after_revision",
        "Still not acceptable after the one permitted revision",
        "c_inconsistent",
        BM552,
        [
            review_response(
                "revise",
                "Scripted: the answer does not state both amounts.",
                missing=["Brightline BM-552 bank transfer amount"],
                feedback="State both amounts.",
            ),
            review_response("revise", "Scripted: still incomplete.", feedback="State both amounts."),
        ],
        "revision_limit_reached",
    ),
    Demo(
        "invalid_citations",
        "Invalid citations: the reviewer accepts, the deterministic check does not",
        "a_normal",
        NW118,
        [review_response("accept", "Scripted: accepted."), review_response("accept", "Scripted: accepted.")],
        "citation_check_failed",
        corrupt_citations=True,
    ),
    Demo("malformed_review", "Malformed reviewer response", "a_normal", NW118, [MALFORMED], "reviewer_invalid"),
    Demo(
        "budget",
        "Shared budget exhausted before the revision",
        "a_normal",
        SI0042,
        [
            review_response(
                "revise",
                "Scripted: the bank statement line is missing.",
                missing=["bank statement SI-0042"],
                feedback="Find the bank statement line.",
            )
        ],
        "budget_exhausted",
        top_k=1,
        limits=MultiAgentLimits(max_model_calls=5),
    ),
]
