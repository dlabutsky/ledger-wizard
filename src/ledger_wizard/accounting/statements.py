"""Provisional financial statements and bank reconciliation, computed from balances."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from ledger_wizard.accounting.evidence import amounts_in, locate_quote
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
    statement_balance: Decimal  # as read from the source document
    ledger_balance: Decimal  # provisional ledger, same date
    difference: Decimal | None  # statement - ledger; None if claim unverified
    status: Literal["reconciled", "unreconciled", "unverified"]
    note: str = ""


def bank_reconciliation(
    context: AccountingContext,
    claims: Iterable[BankBalanceClaim],
    posted_entries: list[JournalEntry],
    documents: list[SourceDocument],
) -> list[BankReconciliation]:
    """Compare statement balances (grounded in documents) with the provisional ledger."""
    docs = {d.doc_id: d for d in documents}
    result = []
    for claim in claims:
        ledger_bal = post(context.opening_balances, posted_entries, as_of=claim.date).get(
            claim.account, ZERO
        )
        acc = context.account(claim.account)
        doc = docs.get(claim.evidence.doc_id)
        problem = ""
        if acc is None or acc.control != "bank":
            problem = f"{claim.account} is not a bank account"
        elif doc is None:
            problem = f"unknown document {claim.evidence.doc_id}"
        elif locate_quote(claim.evidence.quote, doc.text) is None:
            problem = "quoted balance not found verbatim in document"
        elif abs(claim.balance) not in amounts_in(claim.evidence.quote):
            problem = "quote does not contain the claimed balance"
        if problem:
            result.append(
                BankReconciliation(
                    account=claim.account,
                    date=claim.date,
                    statement_balance=claim.balance,
                    ledger_balance=ledger_bal,
                    difference=None,
                    status="unverified",
                    note=problem,
                )
            )
            continue
        diff = claim.balance - ledger_bal
        result.append(
            BankReconciliation(
                account=claim.account,
                date=claim.date,
                statement_balance=claim.balance,
                ledger_balance=ledger_bal,
                difference=diff,
                status="reconciled" if diff == 0 else "unreconciled",
            )
        )
    return result
