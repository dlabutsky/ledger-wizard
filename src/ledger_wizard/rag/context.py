"""Context construction: retrieved chunks -> deduplicated, budgeted, clearly delimited sources.

* Every source is a complete retrieved chunk with its own chunk identity, document ID, document type and
  original character offsets. Chunk text is never shortened.
* Chunks are token windows (256 tokens, 32 shared with the neighbour), so a chunk can start or end in the
  middle of a line. Text that spans a chunk boundary is complete only in the chunk that contains all of it;
  keeping whole chunks keeps every quote that a retrieved chunk supports verifiable.
* Duplicates: a chunk whose span lies entirely inside one already-included chunk of the same document adds
  nothing and is dropped. A chunk that only *partially* overlaps others is kept whole, so the shared text is
  sent twice and counts twice against the budget (``overlaps`` names the sources it shares text with). A chunk
  covered only by the *union* of several others is kept too: a quote across their boundary may exist only in it.
* Budget: sources are added in rank order while the estimated size of their text stays within the budget. A
  chunk that does not fit is skipped entirely and listed as omitted; later, smaller chunks may still fit.
* Estimate: ``ceil(characters / 3)`` of the source text. This is a rough planning figure, not a token count
  and not a hard model limit; Claude's tokenizer is not available offline. The estimated size of the whole
  request (system prompt, tool schema, question and sources) is computed the same way, and the exact input
  and output tokens come from the API response afterwards. In the Checkpoint 8.1 live run the actual input
  tokens were 1.44–1.56 times the estimated request size; that ratio includes the tool schema's rendering and
  provider overhead, so it is not a measure of the source-text estimate alone.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.search import RankedHit

DEFAULT_CONTEXT_BUDGET = 3000  # estimated tokens of source text (not a hard model-token limit)
CHARS_PER_TOKEN_ESTIMATE = 3


def estimate_tokens(text: str) -> int:
    """Rough token *estimate* (not a count): ceil(len(text) / 3)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE)


@dataclass(frozen=True)
class ContextSource:
    label: str  # S1, S2, ... in rank order of inclusion
    chunk_id: str
    doc_id: str
    doc_type: str | None
    char_start: int  # offsets of ``text`` (the complete chunk) in the original document
    char_end: int
    text: str
    rank: int  # retrieval rank of the chunk
    overlaps: tuple[str, ...] = ()  # labels of earlier sources that share some of this text
    estimated_tokens: int = 0


@dataclass(frozen=True)
class SkippedChunk:
    chunk_id: str
    doc_id: str
    rank: int
    reason: str  # "duplicate" (inside an already-included chunk) or "budget"
    estimated_tokens: int = 0


@dataclass
class ContextPack:
    sources: list[ContextSource] = field(default_factory=list)
    skipped: list[SkippedChunk] = field(default_factory=list)
    budget: int = DEFAULT_CONTEXT_BUDGET
    estimated_tokens: int = 0

    def source(self, chunk_id: str) -> ContextSource | None:
        return next((s for s in self.sources if s.chunk_id == chunk_id), None)


def build_context(hits: list[RankedHit], scenario: Scenario, budget: int = DEFAULT_CONTEXT_BUDGET) -> ContextPack:
    """Turn ranked retrieval hits into the sources the model will see (see module docstring)."""
    if budget < 1:
        raise ValueError("the context budget must be at least 1 estimated token")
    docs = {d.doc_id: d for d in scenario.documents}
    pack = ContextPack(budget=budget)
    for h in sorted(hits, key=lambda x: x.rank):
        c = h.hit
        same_doc = [s for s in pack.sources if s.doc_id == c.doc_id]
        if any(s.char_start <= c.char_start and c.char_end <= s.char_end for s in same_doc):
            pack.skipped.append(SkippedChunk(c.chunk_id, c.doc_id, h.rank, "duplicate"))
            continue
        text = docs[c.doc_id].text[c.char_start : c.char_end]  # the current document, at the chunk's own offsets
        tokens = estimate_tokens(text)
        if pack.estimated_tokens + tokens > budget:
            pack.skipped.append(SkippedChunk(c.chunk_id, c.doc_id, h.rank, "budget", tokens))
            continue
        overlaps = tuple(s.label for s in same_doc if s.char_start < c.char_end and c.char_start < s.char_end)
        pack.sources.append(
            ContextSource(
                label=f"S{len(pack.sources) + 1}",
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                doc_type=c.doc_type,
                char_start=c.char_start,
                char_end=c.char_end,
                text=text,
                rank=h.rank,
                overlaps=overlaps,
                estimated_tokens=tokens,
            )
        )
        pack.estimated_tokens += tokens
    return pack


def render_sources(pack: ContextPack) -> str:
    """The sources as a JSON array labelled as untrusted data. The delimiting keeps document text structurally
    apart from the instructions, but it does not prevent prompt injection: a model can still act on text it reads.
    The actual boundaries are elsewhere: read-only tools, scenario isolation, deterministic validation, citation
    checks against the supplied sources, and bounded execution. None of them guarantees immunity."""
    return json.dumps(
        [
            {
                "chunk_id": s.chunk_id,
                "doc_id": s.doc_id,
                "doc_type": s.doc_type,
                "chars": [s.char_start, s.char_end],
                "text": s.text,
            }
            for s in pack.sources
        ],
        ensure_ascii=False,
        indent=1,
    )
