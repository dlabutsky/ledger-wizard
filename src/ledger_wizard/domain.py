"""Core domain models.

Two groups of models live here:

* Inputs: accounting context and source documents (loaded from scenario files).
* Proposal: what the LLM agent may submit (journal entries, issues, bank balance
  claims). These models deliberately contain NO status fields and reject unknown
  fields, so the model cannot assign validation or approval statuses.
* Assessment: what deterministic code produces (findings and entry statuses).

All money is ``Decimal``. Balances use a signed convention: debit positive,
credit negative.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------- inputs


class AccountType(StrEnum):
    ASSET = "asset"
    LIABILITY = "liability"
    EQUITY = "equity"
    REVENUE = "revenue"
    EXPENSE = "expense"


class Account(BaseModel):
    code: str
    name: str
    type: AccountType
    # Control accounts carry counterparty-level detail (a minimal subledger).
    control: Literal["none", "ap", "ar", "bank"] = "none"

    @property
    def account_class(self) -> str:
        """Class used by posting rules: the control kind if any, else the type."""
        return self.control if self.control != "none" else self.type.value


class PostingRule(BaseModel):
    """Which account classes an event type may debit/credit."""

    kind: Literal["recognition", "settlement"]
    debit: list[str]
    credit: list[str]


class AccountingContext(BaseModel):
    company: str
    currency: str = "EUR"
    period_start: dt.date
    period_end: dt.date
    accounts: list[Account]
    opening_balances: dict[str, Decimal]  # signed, debit positive
    policies: list[str] = []
    posting_rules: dict[str, PostingRule]

    def account(self, code: str) -> Account | None:
        return next((a for a in self.accounts if a.code == code), None)


class SourceDocument(BaseModel):
    doc_id: str
    filename: str
    doc_type: str | None = None
    title: str = ""
    text: str


# ------------------------------------------------------------------------- proposal


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceRef(_Strict):
    doc_id: str
    quote: str = Field(description="Verbatim text copied from the document.")


class JournalLine(_Strict):
    account: str
    side: Literal["debit", "credit"]
    amount: Decimal
    counterparty: str | None = None


class JournalEntry(_Strict):
    """A proposed journal entry = one economic event. Carries no status."""

    entry_id: str
    date: dt.date
    description: str
    event_type: str
    document_ref: str  # e.g. the invoice number the event belongs to
    payment_ref: str | None = None  # bank / payment transaction reference
    currency: str = "EUR"
    lines: list[JournalLine]
    evidence: list[EvidenceRef]
    explanation: str = ""
    confidence: Literal["high", "medium", "low"] = "high"

    @property
    def total_debit(self) -> Decimal:
        return sum((ln.amount for ln in self.lines if ln.side == "debit"), Decimal(0))

    @property
    def total_credit(self) -> Decimal:
        return sum((ln.amount for ln in self.lines if ln.side == "credit"), Decimal(0))

    @property
    def counterparty(self) -> str | None:
        return next((ln.counterparty for ln in self.lines if ln.counterparty), None)


class ReviewIssue(_Strict):
    kind: Literal["contradiction", "missing_info", "possible_duplicate", "other"]
    description: str
    doc_ids: list[str] = []
    entry_ids: list[str] = []


class BankBalanceClaim(_Strict):
    """A bank statement balance the agent read from a document."""

    account: str
    date: dt.date
    balance: Decimal
    evidence: EvidenceRef


class Proposal(_Strict):
    entries: list[JournalEntry] = []
    issues: list[ReviewIssue] = []
    bank_balances: list[BankBalanceClaim] = []
    summary: str = ""


# ----------------------------------------------------------------------- assessment


class Severity(StrEnum):
    ERROR = "error"  # entry cannot be posted
    REVIEW = "review"  # human must decide; excluded from provisional ledger
    WARNING = "warning"  # informational


class EntryStatus(StrEnum):
    VALIDATED = "validated"  # passed deterministic checks (not "correct")
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class Finding(BaseModel):
    severity: Severity
    category: str
    message: str
    entry_id: str | None = None


class ResolvedEvidence(BaseModel):
    doc_id: str
    quote: str
    start: int  # span in the normalized document text
    end: int
    contains_amount: bool


class EntryAssessment(BaseModel):
    entry_id: str
    status: EntryStatus
    findings: list[Finding] = []
    evidence: list[ResolvedEvidence] = []


class ValidationReport(BaseModel):
    assessments: list[EntryAssessment]  # aligned with Proposal.entries
    general: list[Finding] = []

    @property
    def has_errors(self) -> bool:
        """Any rejected entry or any proposal-level error (e.g. an invalid bank balance claim)."""
        return any(a.status == EntryStatus.REJECTED for a in self.assessments) or any(
            f.severity == Severity.ERROR for f in self.general
        )
