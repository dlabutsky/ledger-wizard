"""Context construction: retrieved chunks -> deduplicated, budgeted, clearly delimited sources.

* Every source keeps its document ID, chunk identity, document type and original character offsets.
* Overlapping chunks of the same document (the chunker overlaps neighbours by 32 tokens) are not sent
  twice: a lower-ranked chunk keeps only the part not already included, with its offsets adjusted to
  that part. A chunk fully covered by higher-ranked ones is dropped as a duplicate.
* Budget: sources are added in rank order while the *estimated* context size stays within the budget.
  A source that does not fit is left out entirely and listed as omitted, never truncated, so no
  partial financial line reaches the model.
* Token estimate: ``ceil(characters / 3)``. Claude's tokenizer is not available offline; English
  prose averages about 4 characters per token, while numbers, IDs and punctuation in financial text
  need more tokens, so 3 is deliberately conservative. It is an estimate, not a token count. The exact
  input and output token counts come from the API response after the call.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval.search import RankedHit

DEFAULT_CONTEXT_BUDGET = 3000  # estimated tokens for all sources together
CHARS_PER_TOKEN_ESTIMATE = 3


def estimate_tokens(text: str) -> int:
    """Conservative token *estimate* (not a count): ceil(len(text) / 3)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN_ESTIMATE)


@dataclass(frozen=True)
class ContextSource:
    label: str  # S1, S2, ... in rank order of inclusion
    chunk_id: str
    doc_id: str
    doc_type: str | None
    char_start: int  # offsets of ``text`` in the original document
    char_end: int
    text: str
    rank: int  # retrieval rank of the chunk
    trimmed: bool = False  # True if an overlap with a higher-ranked chunk was removed
    estimated_tokens: int = 0


@dataclass(frozen=True)
class SkippedChunk:
    chunk_id: str
    doc_id: str
    rank: int
    reason: str  # "duplicate" (covered by higher-ranked chunks) or "budget"
    estimated_tokens: int = 0


@dataclass
class ContextPack:
    sources: list[ContextSource] = field(default_factory=list)
    skipped: list[SkippedChunk] = field(default_factory=list)
    budget: int = DEFAULT_CONTEXT_BUDGET
    estimated_tokens: int = 0

    def source(self, chunk_id: str) -> ContextSource | None:
        return next((s for s in self.sources if s.chunk_id == chunk_id), None)


def _uncovered(start: int, end: int, covered: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Parts of [start, end) not inside any covered interval."""
    parts = [(start, end)]
    for c_start, c_end in covered:
        nxt = []
        for p_start, p_end in parts:
            if c_end <= p_start or c_start >= p_end:
                nxt.append((p_start, p_end))
                continue
            if p_start < c_start:
                nxt.append((p_start, c_start))
            if c_end < p_end:
                nxt.append((c_end, p_end))
        parts = nxt
    return parts


def build_context(hits: list[RankedHit], scenario: Scenario, budget: int = DEFAULT_CONTEXT_BUDGET) -> ContextPack:
    """Turn ranked retrieval hits into the sources the model will see (see module docstring)."""
    if budget < 1:
        raise ValueError("the context budget must be at least 1 estimated token")
    docs = {d.doc_id: d for d in scenario.documents}
    pack = ContextPack(budget=budget)
    covered: dict[str, list[tuple[int, int]]] = {}
    for h in sorted(hits, key=lambda x: x.rank):
        c = h.hit
        parts = _uncovered(c.char_start, c.char_end, covered.get(c.doc_id, []))
        if not parts:
            pack.skipped.append(SkippedChunk(c.chunk_id, c.doc_id, h.rank, "duplicate"))
            continue
        # The chunker's windows overlap only at their ends, so one part remains; anything else keeps the full
        # chunk (duplicated text is preferable to a gap in the evidence).
        start, end = parts[0] if len(parts) == 1 else (c.char_start, c.char_end)
        text = docs[c.doc_id].text[start:end]
        tokens = estimate_tokens(text)
        if pack.estimated_tokens + tokens > budget:
            pack.skipped.append(SkippedChunk(c.chunk_id, c.doc_id, h.rank, "budget", tokens))
            continue
        pack.sources.append(ContextSource(
            label=f"S{len(pack.sources) + 1}", chunk_id=c.chunk_id, doc_id=c.doc_id, doc_type=c.doc_type,
            char_start=start, char_end=end, text=text, rank=h.rank, trimmed=(start, end) != (c.char_start, c.char_end),
            estimated_tokens=tokens,
        ))
        pack.estimated_tokens += tokens
        covered.setdefault(c.doc_id, []).append((c.char_start, c.char_end))
    return pack


def render_sources(pack: ContextPack) -> str:
    """The sources as a JSON array: unambiguous delimiting, so document text can never pose as instructions."""
    return json.dumps([
        {"chunk_id": s.chunk_id, "doc_id": s.doc_id, "doc_type": s.doc_type,
         "chars": [s.char_start, s.char_end], "text": s.text}
        for s in pack.sources
    ], ensure_ascii=False, indent=1)
