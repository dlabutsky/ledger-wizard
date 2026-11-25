"""Text helpers for evidence grounding: quote location and amount detection."""

from __future__ import annotations

import re
from decimal import Decimal

_WS = re.compile(r"\s+")
# English number format: 1,200.00 / 1200.00 / 800
_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?")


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
    """All numbers in the text as Decimals (sign ignored)."""
    return {Decimal(m.replace(",", "")) for m in _AMOUNT.findall(text)}
