"""Text helpers for evidence grounding: quote location and amount detection."""

from __future__ import annotations

import re
from decimal import Decimal

_WS = re.compile(r"\s+")
# A standalone number in English format (1,200.00 / 1200.00 / 900), optionally negative.
# Not part of an identifier or date: no letter, digit, '/', '.', ',' or '-' directly before it
# (a leading minus is allowed only after a non-word character), and no letter, digit or '/'
# (or '.', ',' or '-' followed by a digit) directly after it. So NW-118, 2026-03-20, 31/03/2025,
# TRX-55012 and D003 yield nothing.
_NUMBER = re.compile(
    r"(?<![\w./,-])-?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d{2})?(?![\w/]|[.,-]\d)"
)
_CURRENCY_BEFORE = re.compile(r"(?:\b(?:EUR|USD|GBP)\s?|[$€£]\s?)$", re.IGNORECASE)


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().casefold()


def locate_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Span of the quote in the normalized text, or None if not present verbatim."""
    q = normalize(quote)
    if not q:
        return None
    start = normalize(text).find(q)
    return None if start < 0 else (start, start + len(q))


def amounts_in(text: str) -> set[Decimal]:
    """Monetary amounts in the text, as absolute Decimals.

    A number counts as money if it has exactly two decimals (800.00, 1,200.00, $1,682.26) or if a
    currency marker (EUR, USD, GBP, $, €, £) directly precedes it (EUR 900). Plain integers such as
    quantities, day counts, years or reference numbers are not money. Not a universal parser: it
    covers the English formats used in this project's documents.
    """
    found = set()
    for m in _NUMBER.finditer(text):
        if m.group("dec") or _CURRENCY_BEFORE.search(text[:m.start()]):
            found.add(Decimal(m.group("int").replace(",", "") + (m.group("dec") or "")))
    return found
