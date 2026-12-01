"""Deterministic citation validation (structural, not semantic).

A citation is *verified* when:
* its chunk_id is one of the sources actually given to the model;
* its quote occurs in that source's text (whitespace- and case-insensitive);
* the quote's offsets in the original document are valid and the document text there is unchanged.

An ``answered`` or ``conflicting_evidence`` response must contain at least one citation.

Matching a quote proves that the quoted text is real and came from what the model saw. It does NOT
prove that every claim in the answer follows from the quote; that would need semantic checking (e.g.
a human or a separate judge), which is out of scope here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.context import ContextPack
from ledger_wizard.rag.generation import RagAnswer


@dataclass(frozen=True)
class CitationCheck:
    chunk_id: str
    quote: str
    verified: bool
    problem: str = ""
    doc_id: str | None = None
    char_start: int | None = None  # offsets of the quote in the original document
    char_end: int | None = None


def find_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Offsets of ``quote`` in ``text``, ignoring differences in whitespace and letter case."""
    words = quote.split()
    if not words:
        return None
    m = re.search(r"\s+".join(map(re.escape, words)), text, re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def check_citations(answer: RagAnswer, pack: ContextPack, scenario: Scenario) -> tuple[list[CitationCheck], list[str]]:
    """Per-citation checks and answer-level problems (empty lists of problems = structurally valid)."""
    docs = {d.doc_id: d for d in scenario.documents}
    checks = []
    for c in answer.citations:
        source = pack.source(c.chunk_id)
        if source is None:
            checks.append(CitationCheck(c.chunk_id, c.quote, False, "chunk was not among the provided sources"))
            continue
        span = find_quote(c.quote, source.text)
        if span is None:
            checks.append(CitationCheck(c.chunk_id, c.quote, False, "quote not found in the cited source",
                                        source.doc_id))
            continue
        start, end = source.char_start + span[0], source.char_start + span[1]
        doc = docs.get(source.doc_id)
        if doc is None or not 0 <= start < end <= len(doc.text) or doc.text[start:end] != source.text[span[0]:span[1]]:
            checks.append(CitationCheck(c.chunk_id, c.quote, False, "document or offsets no longer match the source",
                                        source.doc_id, start, end))
            continue
        checks.append(CitationCheck(c.chunk_id, c.quote, True, "", source.doc_id, start, end))
    problems = []
    if answer.status in ("answered", "conflicting_evidence") and not answer.citations:
        problems.append(f"a {answer.status.replace('_', ' ')} response must cite at least one source")
    if any(not ch.verified for ch in checks):
        problems.append(f"{sum(not ch.verified for ch in checks)} of {len(checks)} citation(s) failed verification")
    return checks, problems
