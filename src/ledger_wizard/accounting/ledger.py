"""Posting, general ledger and trial balance. Balances are signed: debit positive."""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal

from pydantic import BaseModel

from ledger_wizard.domain import AccountingContext, JournalEntry

ZERO = Decimal("0.00")


def signed(side: str, amount: Decimal) -> Decimal:
    return amount if side == "debit" else -amount


def post(
    opening: dict[str, Decimal],
    entries: Iterable[JournalEntry],
    as_of: dt.date | None = None,
) -> dict[str, Decimal]:
    """Replay entries on top of opening balances. Refuses unbalanced entries."""
    balances: dict[str, Decimal] = defaultdict(lambda: ZERO, opening)
    for entry in entries:
        if entry.total_debit != entry.total_credit:
            raise ValueError(f"entry {entry.entry_id} is unbalanced; cannot post")
        if as_of is not None and entry.date > as_of:
            continue
        for line in entry.lines:
            balances[line.account] += signed(line.side, line.amount)
    return dict(balances)


class LedgerRow(BaseModel):
    date: dt.date
    entry_id: str
    description: str
    debit: Decimal
    credit: Decimal
    balance: Decimal


class LedgerAccount(BaseModel):
    code: str
    name: str
    opening: Decimal
    rows: list[LedgerRow]
    closing: Decimal


def general_ledger(
    context: AccountingContext, entries: Iterable[JournalEntry]
) -> list[LedgerAccount]:
    ordered = sorted(entries, key=lambda e: (e.date, e.entry_id))
    result = []
    for acc in context.accounts:
        balance = context.opening_balances.get(acc.code, ZERO)
        opening = balance
        rows = []
        for entry in ordered:
            for line in entry.lines:
                if line.account != acc.code:
                    continue
                balance += signed(line.side, line.amount)
                rows.append(
                    LedgerRow(
                        date=entry.date,
                        entry_id=entry.entry_id,
                        description=entry.description,
                        debit=line.amount if line.side == "debit" else ZERO,
                        credit=line.amount if line.side == "credit" else ZERO,
                        balance=balance,
                    )
                )
        if rows or opening:
            result.append(
                LedgerAccount(code=acc.code, name=acc.name, opening=opening, rows=rows, closing=balance)
            )
    return result


class TrialBalanceRow(BaseModel):
    code: str
    name: str
    debit: Decimal
    credit: Decimal


class TrialBalance(BaseModel):
    rows: list[TrialBalanceRow]
    total_debit: Decimal
    total_credit: Decimal

    @property
    def balanced(self) -> bool:
        return self.total_debit == self.total_credit


def trial_balance(context: AccountingContext, balances: dict[str, Decimal]) -> TrialBalance:
    rows = []
    for acc in context.accounts:
        bal = balances.get(acc.code, ZERO)
        if bal == 0:
            continue
        rows.append(
            TrialBalanceRow(
                code=acc.code,
                name=acc.name,
                debit=bal if bal > 0 else ZERO,
                credit=-bal if bal < 0 else ZERO,
            )
        )
    unknown = set(balances) - {a.code for a in context.accounts}
    if unknown:
        raise ValueError(f"balances for accounts not in chart: {sorted(unknown)}")
    return TrialBalance(
        rows=rows,
        total_debit=sum((r.debit for r in rows), ZERO),
        total_credit=sum((r.credit for r in rows), ZERO),
    )
