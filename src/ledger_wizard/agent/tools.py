"""The agent's three tools.

The tool logic is plain functions over (context, documents, input) with no LLM
or SDK dependency, so it can be reused from MCP, LangGraph or tests. ``Toolbox``
only adds per-run state (which documents were already sent, the last proposal)
and name-based dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ledger_wizard.accounting.validation import validate
from ledger_wizard.domain import (
    AccountingContext,
    Proposal,
    Severity,
    SourceDocument,
    ValidationReport,
)

# ------------------------------------------------------------------ JSON schemas

_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}


def _obj(props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_CODE = "exact account code from get_accounting_context (the code only, never the account name or a description)"
_EVIDENCE = _obj({"doc_id": _STR, "quote": {"type": "string", "description": "verbatim text from the document"}})
_LINE = _obj(
    {
        "account": {"type": "string", "description": _CODE},
        "side": {"type": "string", "enum": ["debit", "credit"]},
        "amount": {"type": "string", "description": "decimal string, e.g. 1000.00"},
        "counterparty": {"type": ["string", "null"], "description": "required on AP/AR lines"},
    }
)
_ENTRY = _obj(
    {
        "entry_id": _STR,
        "date": {"type": "string", "description": "YYYY-MM-DD"},
        "description": _STR,
        "event_type": _STR,
        "document_ref": {"type": "string", "description": "invoice number the event belongs to"},
        "payment_ref": {"type": ["string", "null"], "description": "bank/payment transaction reference"},
        "currency": _STR,
        "lines": {"type": "array", "items": _LINE},
        "evidence": {"type": "array", "items": _EVIDENCE},
        "explanation": {"type": "string", "description": "brief rationale; informational remarks go here"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    }
)
_ISSUE = _obj(
    {
        "kind": {"type": "string", "enum": ["contradiction", "missing_info", "possible_duplicate", "other"]},
        "description": _STR,
        "doc_ids": {"type": "array", "items": _STR},
        "entry_ids": {
            "type": "array",
            "items": _STR,
            "description": (
                "only entries whose own correctness is in doubt because of this issue; each listed entry is "
                "held back from the ledger. Empty if the disputed transaction was omitted."
            ),
        },
    }
)
_ISSUE_ARRAY = {
    "type": "array",
    "items": _ISSUE,
    "description": (
        "unresolved problems that need human action (conflicting documents, information missing to record "
        "an event, possible duplicates). Not issues: normal open receivables/payables, correct partial "
        "payments, documents that need no entry."
    ),
}
_BANK = _obj(
    {
        "account": {"type": "string", "description": "exact code of the bank account (class bank); " + _CODE},
        "date": {"type": "string", "description": "YYYY-MM-DD"},
        "balance": {"type": "string", "description": "statement closing balance"},
        "evidence": _EVIDENCE,
    }
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "read_documents",
        "description": "Return the full text of the given source documents.",
        "input_schema": _obj({"doc_ids": {"type": "array", "items": _STR}}),
        "strict": True,
    },
    {
        "name": "get_accounting_context",
        "description": "Return chart of accounts, opening balances, period, policies and allowed event types.",
        "input_schema": _obj({}),
        "strict": True,
    },
    {
        "name": "submit_proposal",
        "description": (
            "Submit the complete final proposal. It is validated deterministically; if rejected, "
            "fix the listed errors and resubmit the full proposal."
        ),
        "input_schema": _obj(
            {
                "entries": {"type": "array", "items": _ENTRY},
                "issues": _ISSUE_ARRAY,
                "bank_balances": {"type": "array", "items": _BANK},
                "summary": {
                    "type": "string",
                    "description": "brief; informational remarks (open balances, "
                    "documents needing no entry) go here, not in issues",
                },
            }
        ),
        "strict": True,
    },
]


# ------------------------------------------------------------------ tool functions


def read_documents(
    documents: list[SourceDocument], doc_ids: list[str], already_sent: set[str]
) -> tuple[str, list[str], bool]:
    """Returns (content, newly_sent_ids, is_error). Re-requests get a one-line stub."""
    by_id = {d.doc_id: d for d in documents}
    parts, sent = [], []
    for doc_id in doc_ids:
        doc = by_id.get(doc_id)
        if doc is None:
            parts.append(f'<error>unknown doc_id "{doc_id}"; available: {", ".join(by_id)}</error>')
        elif doc_id in already_sent or doc_id in sent:
            parts.append(f'<doc id="{doc_id}">already provided above</doc>')
        else:
            parts.append(f'<doc id="{doc_id}" type="{doc.doc_type}">\n{doc.text.strip()}\n</doc>')
            sent.append(doc_id)
    all_unknown = bool(doc_ids) and all(d not in by_id for d in doc_ids)
    return "\n".join(parts) or "<error>no doc_ids given</error>", sent, all_unknown or not doc_ids


def get_accounting_context(context: AccountingContext) -> str:
    c = context
    lines = [
        f"company: {c.company}; currency: {c.currency}; period: {c.period_start}..{c.period_end}",
        "accounts (code | name | class):",
        *(f"{a.code} | {a.name} | {a.account_class}" for a in c.accounts),
        "opening balances (debit +, credit -): " + "; ".join(f"{k} {v}" for k, v in c.opening_balances.items()),
        "event_types (kind: allowed debit classes / allowed credit classes):",
        *(f"{k} ({r.kind}): {','.join(r.debit)} / {','.join(r.credit)}" for k, r in c.posting_rules.items()),
        "policies:",
        *(f"- {p}" for p in c.policies),
    ]
    return "\n".join(lines)


@dataclass
class SubmitResult:
    accepted: bool
    content: str
    proposal: Proposal | None = None
    report: ValidationReport | None = None


def submit_proposal(context: AccountingContext, documents: list[SourceDocument], raw: dict[str, Any]) -> SubmitResult:
    """Parse and validate. Rejected only for hard errors; review flags are acceptable."""
    try:
        proposal = Proposal.model_validate(raw)
    except ValidationError as exc:
        errs = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_url=False)[:8]]
        return SubmitResult(False, "REJECTED: invalid proposal format.\n" + "\n".join(errs))
    report = validate(proposal, context, documents)
    errors, reviews = [], []
    labelled = [(a.entry_id, f) for a in report.assessments for f in a.findings]
    labelled += [("proposal", f) for f in report.general]
    for label, f in labelled:
        line = f"{label} [{f.category}] {f.message}"
        (errors if f.severity == Severity.ERROR else reviews).append(line)
    if errors:
        content = "REJECTED. Fix these errors and resubmit the full proposal:\n" + "\n".join(errors)
        if reviews:
            content += "\nReview flags (no fix required):\n" + "\n".join(reviews)
        return SubmitResult(False, content, proposal, report)
    statuses = "; ".join(f"{a.entry_id} {a.status.value}" for a in report.assessments)
    content = f"ACCEPTED. {statuses or 'no entries'}"
    if reviews:
        content += "\nReview flags:\n" + "\n".join(reviews)
    return SubmitResult(True, content, proposal, report)


# ------------------------------------------------------------------------ dispatch


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    accepted: bool = False  # only for an accepted submit_proposal


@dataclass
class Toolbox:
    context: AccountingContext
    documents: list[SourceDocument]
    sent_docs: set[str] = field(default_factory=set)
    last_proposal: Proposal | None = None
    accepted_proposal: Proposal | None = None  # once set, never replaced

    def execute(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name == "submit_proposal" and self.accepted_proposal is not None:
            return ToolOutcome("a proposal was already accepted; further submissions are ignored", is_error=True)
        try:
            if name == "read_documents":
                content, sent, is_error = read_documents(self.documents, list(args.get("doc_ids", [])), self.sent_docs)
                self.sent_docs.update(sent)
                return ToolOutcome(content, is_error=is_error)
            if name == "get_accounting_context":
                return ToolOutcome(get_accounting_context(self.context))
            if name == "submit_proposal":
                result = submit_proposal(self.context, self.documents, args)
                if result.proposal is not None:
                    self.last_proposal = result.proposal
                if result.accepted:
                    self.accepted_proposal = result.proposal
                return ToolOutcome(result.content, is_error=not result.accepted, accepted=result.accepted)
            return ToolOutcome(f"unknown tool {name}", is_error=True)
        except Exception as exc:  # a tool failure must reach the model, not crash the run
            return ToolOutcome(f"tool error: {type(exc).__name__}: {exc}", is_error=True)
