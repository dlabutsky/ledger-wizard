"""Deterministic citation validation (structural, not semantic).

A citation is *verified* when:
* its chunk_id is one of the sources actually given to the model;
* its quote occurs in that source's text. Matching normalizes only whitespace (any run of spaces,
  tabs or newlines matches any other run) and letter case; punctuation must match exactly, so a quote
  with an added trailing full stop fails;
* the quote has at least ``MIN_QUOTE_CHARS`` (8) non-whitespace characters. This is a structural heuristic
  against quotes so short that they match almost anywhere (a single "E" or "0"); it is not semantic validation of
  the evidence. Every citation recorded in the live and mock runs has at least 8;
* the quote's offsets in the original document are valid and the document text there equals the source
  text. This is a defensive consistency check, not a freshness mechanism: index freshness is enforced
  during retrieval (``require_current_index``).

An ``answered`` or ``conflicting_evidence`` response must contain at least one citation. A citation-free
``insufficient_evidence`` answer is valid but has nothing to verify (``RagResult.citation_state``
``"no_citations"``), which is reported separately from verified citations.

The prompt asks for short single-line quotes, but a multi-line quote passes this structural check too.
Matching a quote proves that the quoted text is real and came from what the model saw. It does NOT prove
that the quote is relevant, that it supports every claim in the answer, or that the answer is complete;
that needs semantic review (a human, or later a separate judge).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ledger_wizard.ingestion import Scenario
from ledger_wizard.rag.context import ContextPack
from ledger_wizard.rag.generation import RagAnswer

MIN_QUOTE_CHARS = 8  # non-whitespace characters a quote needs (structural heuristic, not semantic validation)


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
        if len("".join(c.quote.split())) < MIN_QUOTE_CHARS:
            checks.append(
                CitationCheck(
                    c.chunk_id,
                    c.quote,
                    False,
                    f"quote too short: fewer than {MIN_QUOTE_CHARS} non-whitespace characters",
                    source.doc_id,
                )
            )
            continue
        span = find_quote(c.quote, source.text)
        if span is None:
            checks.append(
                CitationCheck(c.chunk_id, c.quote, False, "quote not found in the cited source", source.doc_id)
            )
            continue
        start, end = source.char_start + span[0], source.char_start + span[1]
        doc = docs.get(source.doc_id)
        if (
            doc is None
            or not 0 <= start < end <= len(doc.text)
            or doc.text[start:end] != source.text[span[0] : span[1]]
        ):
            checks.append(
                CitationCheck(
                    c.chunk_id,
                    c.quote,
                    False,
                    "document or offsets no longer match the source",
                    source.doc_id,
                    start,
                    end,
                )
            )
            continue
        checks.append(CitationCheck(c.chunk_id, c.quote, True, "", source.doc_id, start, end))
    problems = []
    if answer.status in ("answered", "conflicting_evidence") and not answer.citations:
        problems.append(f"a {answer.status.replace('_', ' ')} response must cite at least one source")
    if any(not ch.verified for ch in checks):
        problems.append(f"{sum(not ch.verified for ch in checks)} of {len(checks)} citation(s) failed verification")
    return checks, problems
