"""BM25 lexical retrieval over the indexed chunks (in memory; no extra search server).

Library: ``rank-bm25`` (Apache-2.0, pure Python + numpy, so it works on Windows / Python 3.14).
It does the term-frequency and document-length bookkeeping; we supply the tokenizer and replace
its IDF with Lucene's non-negative form (see ``_LuceneBM25``).

Tokenization (``tokenize``), designed for accounting documents rather than prose:

* lower-case; thousands separators removed inside numbers (``1,200.00`` -> ``1200.00``);
* identifiers are kept whole *and* split into parts: ``NW-118`` -> ``nw-118``, ``nw``, ``118``;
  ``KC-2026-031`` -> ``kc-2026-031``, ``kc``, ``2026``, ``031``. An exact identifier query therefore
  matches its own document strongly, while a partial one (``BILL``) still matches;
* purely numeric compounds stay whole: amounts (``1200.00``; ``.00`` amounts also as ``1200``),
  dates (``2026-03-20``, ``31/03/2025``) and account numbers (``1002-0060``) are not split into
  noisy fragments such as ``03``;
* a short English stop-word list is removed; a plural ``-s`` is stripped from alphabetic words
  longer than three letters (``invoices`` -> ``invoice``), with no further stemming.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from ledger_wizard.retrieval.store import SearchHit

K1, B = 1.2, 0.75  # Lucene defaults
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or our that the this to was we were will "
    "with your you".split()
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")
_SEPARATOR = re.compile(r"[-/.]")


class NoSearchableTermsError(ValueError):
    """The query tokenizes to nothing (only stop words or punctuation): BM25 has nothing to match.

    A normal outcome for some queries, not a failure of BM25; hybrid search falls back to dense results.
    """


def _word(token: str) -> str:
    if len(token) > 3 and token.isalpha() and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lexical terms of ``text`` (used identically for chunks and queries)."""
    terms: list[str] = []
    for token in _TOKEN.findall(_THOUSANDS.sub("", text.lower())):
        parts = _SEPARATOR.split(token)
        if len(parts) == 1:
            if token not in STOPWORDS:
                terms.append(_word(token))
        elif all(p.isdigit() for p in parts):  # amount, date or account number: keep whole
            terms.append(token)
            if len(parts) == 2 and parts[1] == "00" and "." in token:
                terms.append(parts[0])  # 1200.00 also matches a query for "1200"
        else:  # identifier or compound word: whole token plus its parts
            terms.append(token)
            terms.extend(_word(p) for p in parts if p not in STOPWORDS)
    return terms


class _LuceneBM25(BM25Okapi):
    """Okapi BM25 scoring with Lucene's IDF, ``log(1 + (N - n + 0.5) / (n + 0.5))``.

    rank-bm25's Okapi IDF is negative for terms found in more than half of the chunks and is then
    floored at ``epsilon * mean IDF``. Our scenarios have only 3-8 chunks, so that floor would
    decide many scores; Lucene's form is always positive and monotonic in rarity.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        n = self.corpus_size
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in nd.items()}


def bm25_search(
    chunks: Sequence[SearchHit],
    query: str,
    limit: int,
    doc_type: str | None = None,
) -> list[SearchHit]:
    """Chunks ranked by BM25 (``score`` = BM25 score), best first; at most ``limit``.

    Statistics are computed over all given chunks (the whole scenario), and the document-type filter
    is applied afterwards, so a filter never changes a chunk's score. Chunks sharing no term with the
    query (score 0) are not returned: BM25 can legitimately find nothing.
    """
    terms = tokenize(query)
    if not terms:
        raise NoSearchableTermsError("query has no searchable terms")
    corpus = [tokenize(c.text) for c in chunks]
    if not any(corpus):
        return []
    scores = _LuceneBM25(corpus, k1=K1, b=B).get_scores(terms)
    ranked = sorted(
        (
            dataclasses.replace(c, score=float(s))
            for c, s in zip(chunks, scores, strict=True)
            if s > 0 and (doc_type is None or c.doc_type == doc_type)
        ),
        key=lambda h: (-h.score, h.doc_id, h.chunk_index),
    )
    return ranked[:limit]
