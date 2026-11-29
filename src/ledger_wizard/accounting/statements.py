"""Provisional financial statements and bank reconciliation, computed from balances."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from decimal import Decimal
from typing import Literal, NamedTuple

from pydantic import BaseModel

from ledger_wizard.accounting.evidence import locate_quote, normalize
from ledger_wizard.accounting.ledger import ZERO, post
from ledger_wizard.domain import (
    AccountingContext,
    AccountType,
    BankBalanceClaim,
    JournalEntry,
    SourceDocument,
)


class StatementLine(BaseModel):
    code: str
    name: str
    amount: Decimal  # presented with natural sign (revenue, liabilities, equity positive)


class ProfitAndLoss(BaseModel):
    revenue: list[StatementLine]
    expenses: list[StatementLine]
    total_revenue: Decimal
    total_expenses: Decimal
    net_income: Decimal


class BalanceSheet(BaseModel):
    assets: list[StatementLine]
    liabilities: list[StatementLine]
    equity: list[StatementLine]  # includes the computed current-period result
    total_assets: Decimal
    total_liabilities: Decimal
    total_equity: Decimal

    @property
    def balanced(self) -> bool:
        return self.total_assets == self.total_liabilities + self.total_equity


def _lines(context: AccountingContext, balances: dict[str, Decimal], t: AccountType, sign: int):
    return [
        StatementLine(code=a.code, name=a.name, amount=sign * balances[a.code])
        for a in context.accounts
        if a.type == t and balances.get(a.code, ZERO) != 0
    ]


def profit_and_loss(context: AccountingContext, balances: dict[str, Decimal]) -> ProfitAndLoss:
    revenue = _lines(context, balances, AccountType.REVENUE, -1)
    expenses = _lines(context, balances, AccountType.EXPENSE, 1)
    total_rev = sum((x.amount for x in revenue), ZERO)
    total_exp = sum((x.amount for x in expenses), ZERO)
    return ProfitAndLoss(
        revenue=revenue,
        expenses=expenses,
        total_revenue=total_rev,
        total_expenses=total_exp,
        net_income=total_rev - total_exp,
    )


def balance_sheet(context: AccountingContext, balances: dict[str, Decimal]) -> BalanceSheet:
    """No closing entries are posted; the period result is shown as an equity line."""
    assets = _lines(context, balances, AccountType.ASSET, 1)
    liabilities = _lines(context, balances, AccountType.LIABILITY, -1)
    equity = _lines(context, balances, AccountType.EQUITY, -1)
    net_income = profit_and_loss(context, balances).net_income
    equity.append(StatementLine(code="", name="Current period result", amount=net_income))
    return BalanceSheet(
        assets=assets,
        liabilities=liabilities,
        equity=equity,
        total_assets=sum((x.amount for x in assets), ZERO),
        total_liabilities=sum((x.amount for x in liabilities), ZERO),
        total_equity=sum((x.amount for x in equity), ZERO),
    )


class BankReconciliation(BaseModel):
    account: str
    date: dt.date
    statement_balance: Decimal | None  # as read from the source document
    ledger_balance: Decimal | None  # provisional ledger, same date; None if the account is not a known bank account
    difference: Decimal | None  # statement - ledger; None if claim unverified
    status: Literal["reconciled", "unreconciled", "unverified", "unavailable"]
    doc_id: str | None = None
    note: str = ""


class ClosingBalance(NamedTuple):
    date: dt.date
    amount: Decimal
    start: int  # span of the closing-balance line in the normalized text
    end: int
    currency: str | None = None  # stated or implied statement currency, if the format has one


_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}"
# Format 1 (our synthetic statements): "Closing balance 2026-02-28: 4,000.00" (sign kept).
_CLOSING = re.compile(rf"closing balance (\d{{4}}-\d{{2}}-\d{{2}}) ?: ?(-?{_AMOUNT})")
# Format 2 (imported FinBalance statements): "Closing Balance: $36,015.09" / "Closing Balance: GBP 57,028.77",
# dated by a separate "Date:" / "Document Date:" header line, currency by "Statement Currency: XXX".
_CLOSING_UNDATED = re.compile(rf"closing balance ?: ?(-?)(?:\$|(usd|gbp|eur) )?(-?)({_AMOUNT})")
_HEADER_DATE = re.compile(r"^\s*(?:document )?date:\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})\s*$", re.I | re.M)
_STATEMENT_CURRENCY = re.compile(r"^\s*statement currency:\s*([a-z]{3})\s*$", re.I | re.M)


def _parse_header_date(value: str) -> dt.date | None:
    """ISO (2025-03-31) or DD/MM/YYYY (31/03/2025); None if not a real date."""
    try:
        if "/" in value:
            return dt.datetime.strptime(value, "%d/%m/%Y").date()
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def statement_closing_balance(doc: SourceDocument) -> ClosingBalance | None:
    """The single closing balance stated in a bank statement, or None if absent/ambiguous.

    Deliberately narrow: recognises only the two statement formats used in this project.
    Any ambiguity (several closing balances, several header dates or stated currencies,
    a currency symbol contradicting the stated currency, an invalid date) yields None.
    """
    text = normalize(doc.text)
    dated, undated = list(_CLOSING.finditer(text)), list(_CLOSING_UNDATED.finditer(text))
    if len(dated) + len(undated) != 1:
        return None
    if dated:
        m = dated[0]
        return ClosingBalance(
            dt.date.fromisoformat(m.group(1)), Decimal(m.group(2).replace(",", "")), m.start(), m.end()
        )
    m = undated[0]
    dates = _HEADER_DATE.findall(doc.text)
    stated = [c.upper() for c in _STATEMENT_CURRENCY.findall(doc.text)]
    date = _parse_header_date(dates[0]) if len(dates) == 1 else None
    if date is None or len(stated) > 1:
        return None
    symbol = "USD" if "$" in m.group(0) else (m.group(2) or "").upper() or None
    if symbol and stated and symbol != stated[0]:
        return None
    sign = -1 if (m.group(1) or m.group(3)) else 1
    return ClosingBalance(
        date, sign * Decimal(m.group(4).replace(",", "")), m.start(), m.end(), (stated or [symbol])[0]
    )


def _is_bank_statement(doc: SourceDocument) -> bool:
    return doc.doc_type == "bank_statement" or "closing balance" in normalize(doc.text)


def _verify_claim(
    claim: BankBalanceClaim, context: AccountingContext, docs: dict[str, SourceDocument]
) -> str:
    """Empty string if the claim is the statement's own closing balance, else the problem."""
    acc = context.account(claim.account)
    doc = docs.get(claim.evidence.doc_id)
    if acc is None or acc.control != "bank":
        return f'"{claim.account}" is not a bank account code; ledger balance unknown'
    if doc is None:
        return f"unknown document {claim.evidence.doc_id}"
    closing = statement_closing_balance(doc)
    if closing is None:
        return "no unambiguous closing balance found in the document"
    if closing.currency is not None and closing.currency != context.currency:
        return f"statement currency {closing.currency} differs from reporting currency {context.currency}"
    span = locate_quote(claim.evidence.quote, doc.text)
    if span is None or span[1] <= closing.start or span[0] >= closing.end:
        return "quote is not the statement's closing balance line"
    if claim.date != closing.date or claim.balance != closing.amount:
        return (
            f"claimed {claim.balance} on {claim.date} does not match the statement closing "
            f"balance {closing.amount} on {closing.date}"
        )
    return ""


def bank_reconciliation(
    context: AccountingContext,
    claims: Iterable[BankBalanceClaim],
    posted_entries: list[JournalEntry],
    documents: list[SourceDocument],
) -> list[BankReconciliation]:
    """Compare verified statement closing balances with the provisional ledger.

    A claim counts only if it matches the closing balance independently found in
    the cited statement (amount, sign, date, line). Every bank statement without
    such a claim yields an 'unavailable' result, never a silent pass.
    """
    docs = {d.doc_id: d for d in documents}
    bank_accounts = [a.code for a in context.accounts if a.control == "bank"]

    def ledger_balance(account: str, as_of: dt.date) -> Decimal | None:
        """Unknown or non-bank accounts have no meaningful ledger balance (never shown as 0)."""
        if account not in bank_accounts:
            return None
        return post(context.opening_balances, posted_entries, as_of=as_of).get(account, ZERO)

    result = []
    covered: set[str] = set()
    for claim in claims:
        ledger_bal = ledger_balance(claim.account, claim.date)
        problem = _verify_claim(claim, context, docs)
        covered.add(claim.evidence.doc_id)
        if problem:
            result.append(
                BankReconciliation(
                    account=claim.account,
                    date=claim.date,
                    statement_balance=claim.balance,
                    ledger_balance=ledger_bal,
                    difference=None,
                    status="unverified",
                    doc_id=claim.evidence.doc_id,
                    note=problem,
                )
            )
            continue
        diff = claim.balance - ledger_bal  # verified claims always name a bank account
        result.append(
            BankReconciliation(
                account=claim.account,
                date=claim.date,
                statement_balance=claim.balance,
                ledger_balance=ledger_bal,
                difference=diff,
                status="reconciled" if diff == 0 else "unreconciled",
                doc_id=claim.evidence.doc_id,
            )
        )

    for doc in documents:
        if doc.doc_id in covered or not _is_bank_statement(doc):
            continue
        closing = statement_closing_balance(doc)
        as_of = closing.date if closing else context.period_end
        account = bank_accounts[0] if len(bank_accounts) == 1 else "?"
        result.append(
            BankReconciliation(
                account=account,
                date=as_of,
                statement_balance=None,
                ledger_balance=ledger_balance(account, as_of),
                difference=None,
                status="unavailable",
                doc_id=doc.doc_id,
                note="no verified closing balance reported for this statement",
            )
        )
    return result
