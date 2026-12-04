"""Deterministic validation of a proposal.

Statuses are derived here and only here, from scratch on every call:
any ERROR -> rejected, any REVIEW -> needs_review, otherwise validated.
"Validated" means "passed these checks", not "economically correct".

Check groups (Finding.category):
  structure, arithmetic, account, period, currency, policy  -> per entry
  evidence                                                  -> per entry, vs documents
  duplicate, open_item                                      -> across entries
  agent                                                     -> agent's own flags (can only downgrade)
"""

from __future__ import annotations

from collections import Counter
from decimal import Decimal

from ledger_wizard.accounting.evidence import amounts_in, locate_quote, normalize
from ledger_wizard.domain import (
    AccountingContext,
    EntryAssessment,
    EntryStatus,
    Finding,
    JournalEntry,
    Proposal,
    ResolvedEvidence,
    Severity,
    SourceDocument,
    ValidationReport,
)

CENT = Decimal("0.01")
# Largest amount accepted on an entry line (exclusive). Far beyond any amount in this MVP; it keeps every amount
# within the decimal context, so an absurd value becomes a finding instead of a ``decimal.InvalidOperation``.
MAX_AMOUNT = Decimal("1E15")
MIN_QUOTE_CHARS = 12

E, R, W = Severity.ERROR, Severity.REVIEW, Severity.WARNING


def validate(proposal: Proposal, context: AccountingContext, documents: list[SourceDocument]) -> ValidationReport:
    docs = {d.doc_id: d for d in documents}
    entries = proposal.entries
    findings: list[list[Finding]] = [[] for _ in entries]
    spans: list[list[ResolvedEvidence]] = [[] for _ in entries]

    id_counts = Counter(e.entry_id for e in entries)
    for i, entry in enumerate(entries):
        if id_counts[entry.entry_id] > 1:
            findings[i].append(_f(E, "structure", f"duplicate entry_id {entry.entry_id}", entry))
        findings[i] += _check_entry(entry, context)
        spans[i], ev_findings = _check_evidence(entry, docs)
        findings[i] += ev_findings

    _check_duplicates(entries, spans, context, findings)
    general = _check_bank_claims(proposal, context) + _apply_agent_flags(proposal, docs, findings)
    # Last: settlements depend on the final eligibility of their recognition entries.
    _check_open_items(entries, context, findings)

    assessments = [
        EntryAssessment(entry_id=e.entry_id, status=_status(f), findings=f, evidence=s)
        for e, f, s in zip(entries, findings, spans)
    ]
    return ValidationReport(assessments=assessments, general=general)


def eligible_entries(
    proposal: Proposal, report: ValidationReport, approved_ids: frozenset[str] = frozenset()
) -> list[JournalEntry]:
    """Entries allowed into the provisional ledger: validated ones, plus entries a
    human explicitly approved (never rejected ones - those cannot be posted)."""
    out = []
    for entry, a in zip(proposal.entries, report.assessments, strict=True):
        if a.status == EntryStatus.VALIDATED or (
            a.status == EntryStatus.NEEDS_REVIEW and entry.entry_id in approved_ids
        ):
            out.append(entry)
    return out


def _f(sev: Severity, cat: str, msg: str, entry: JournalEntry | None = None) -> Finding:
    return Finding(severity=sev, category=cat, message=msg, entry_id=entry.entry_id if entry else None)


def _status(findings: list[Finding]) -> EntryStatus:
    severities = {f.severity for f in findings}
    if E in severities:
        return EntryStatus.REJECTED
    if R in severities:
        return EntryStatus.NEEDS_REVIEW
    return EntryStatus.VALIDATED


# ------------------------------------------------------------------ per-entry checks


def _check_entry(entry: JournalEntry, context: AccountingContext) -> list[Finding]:
    out: list[Finding] = []

    def add(sev: Severity, cat: str, msg: str) -> None:
        out.append(_f(sev, cat, msg, entry))

    if len(entry.lines) < 2:
        add(E, "structure", "an entry needs at least two lines")
    if entry.currency != context.currency:
        add(E, "currency", f"currency {entry.currency} not supported; use {context.currency}")
    if not (context.period_start <= entry.date <= context.period_end):
        add(E, "period", f"date {entry.date} outside period {context.period_start}..{context.period_end}")

    rule = context.posting_rules.get(entry.event_type)
    if rule is None:
        add(E, "policy", f"unknown event_type '{entry.event_type}'; allowed: {sorted(context.posting_rules)}")

    for n, line in enumerate(entry.lines, 1):
        if line.amount <= 0:
            add(E, "arithmetic", f"line {n}: amount must be positive")
        elif line.amount >= MAX_AMOUNT:
            add(E, "arithmetic", f"line {n}: amount {line.amount} is not below the supported maximum {MAX_AMOUNT:,.0f}")
        elif line.amount != line.amount.quantize(CENT):
            add(E, "arithmetic", f"line {n}: amount has more than 2 decimals")
        acc = context.account(line.account)
        if acc is None:
            add(E, "account", f"line {n}: unknown account {line.account}")
            continue
        cls = acc.account_class
        if cls in ("ap", "ar") and not line.counterparty:
            add(E, "policy", f"line {n}: counterparty required on {acc.code} {acc.name}")
        if rule is not None:
            allowed = rule.debit if line.side == "debit" else rule.credit
            if cls not in allowed:
                add(
                    E,
                    "policy",
                    f"line {n}: {line.side} {acc.code} {acc.name} ({cls}) not allowed for "
                    f"{entry.event_type}; allowed {line.side} classes: {allowed}",
                )

    if entry.total_debit != entry.total_credit:
        add(E, "arithmetic", f"unbalanced: debits {entry.total_debit} != credits {entry.total_credit}")
    return out


def _check_evidence(
    entry: JournalEntry, docs: dict[str, SourceDocument]
) -> tuple[list[ResolvedEvidence], list[Finding]]:
    out: list[Finding] = []
    spans: list[ResolvedEvidence] = []
    amount = entry.total_debit
    if not entry.evidence:
        out.append(_f(E, "evidence", "no supporting evidence cited", entry))
    for ev in entry.evidence:
        doc = docs.get(ev.doc_id)
        if doc is None:
            out.append(_f(E, "evidence", f"unknown document {ev.doc_id}", entry))
            continue
        if len(normalize(ev.quote)) < MIN_QUOTE_CHARS:
            out.append(_f(R, "evidence", f"quote from {ev.doc_id} too short to identify evidence", entry))
            continue
        span = locate_quote(ev.quote, doc.text)
        if span is None:
            out.append(_f(E, "evidence", f"quote not found verbatim in {ev.doc_id}: '{ev.quote[:60]}'", entry))
            continue
        spans.append(
            ResolvedEvidence(
                doc_id=ev.doc_id,
                quote=ev.quote,
                start=span[0],
                end=span[1],
                contains_amount=amount in amounts_in(ev.quote),
            )
        )
    if spans and not any(s.contains_amount for s in spans):
        out.append(
            _f(R, "evidence", f"no cited quote contains the entry amount {amount}; evidence may not support it", entry)
        )
    return spans, out


# ---------------------------------------------------------------- cross-entry checks


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and a.strip().casefold() == b.strip().casefold()


def _check_duplicates(
    entries: list[JournalEntry],
    spans: list[list[ResolvedEvidence]],
    context: AccountingContext,
    findings: list[list[Finding]],
) -> None:
    """Flag possible duplicate economic events for review (never auto-reject).

    Reusing a document is fine (a bank statement has many lines; several partial
    payments may cite one invoice). Duplicates are judged at transaction level:
    the same amount-bearing text span, the same payment reference, or the same
    counterparty + amount + date within one event type.
    """
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            if a.event_type != b.event_type:
                continue
            rule = context.posting_rules.get(a.event_type)
            reason = None
            shared = _overlapping_transaction_span(spans[i], spans[j])
            if shared:
                reason = f"both cite the same transaction text in {shared}"
            elif _same(a.payment_ref, b.payment_ref):
                reason = f"same payment_ref {a.payment_ref}"
            elif rule and rule.kind == "recognition" and _same(a.document_ref, b.document_ref):
                reason = f"same document_ref {a.document_ref}"
            elif _same(a.counterparty, b.counterparty) and a.total_debit == b.total_debit and a.date == b.date:
                reason = "same counterparty, amount and date"
            if reason:
                findings[i].append(_f(R, "duplicate", f"possible duplicate of {b.entry_id}: {reason}", a))
                findings[j].append(_f(R, "duplicate", f"possible duplicate of {a.entry_id}: {reason}", b))


def _overlapping_transaction_span(xs: list[ResolvedEvidence], ys: list[ResolvedEvidence]) -> str | None:
    for x in xs:
        for y in ys:
            if x.doc_id == y.doc_id and x.contains_amount and y.contains_amount and x.start < y.end and y.start < x.end:
                return x.doc_id
    return None


def _check_open_items(entries: list[JournalEntry], context: AccountingContext, findings: list[list[Finding]]) -> None:
    """Replay AP/AR open items per (control account, counterparty, document_ref); flag over-settlement.

    Entries with errors are ignored. Only recognitions that are themselves eligible
    for posting open items. Events are replayed in date order. A settlement needs
    review if it exceeds the open amount, precedes its recognition, depends on a
    non-eligible recognition, or settles an unknown item. Partial payments are fine.
    Runs after duplicate and agent-flag checks so their review findings count.

    The key includes the AP/AR control account(s) an entry posts to, so a receivable can never be settled by a
    supplier payment (or a payable by a customer receipt) that shares a counterparty and reference.
    Conservative by design: a settlement that itself needs review still reduces the open amount for later
    settlements of the same item.
    """

    def control_amount(entry: JournalEntry) -> Decimal:
        total = Decimal(0)
        for line in entry.lines:
            acc = context.account(line.account)
            if acc is not None and acc.account_class in ("ap", "ar"):
                total += line.amount
        return total

    def key(entry: JournalEntry) -> tuple[str, str, str]:
        control = ",".join(
            sorted(
                {
                    line.account
                    for line in entry.lines
                    if (acc := context.account(line.account)) is not None and acc.account_class in ("ap", "ar")
                }
            )
        )
        return (control, (entry.counterparty or "").strip().casefold(), entry.document_ref.strip().casefold())

    def kind(e: JournalEntry) -> str:
        return context.posting_rules[e.event_type].kind

    # Entries with errors never post; skip them entirely.
    candidates = [
        (i, e)
        for i, e in enumerate(entries)
        if e.event_type in context.posting_rules and not any(f.severity == E for f in findings[i])
    ]
    # A recognition opens an item only if it will itself post (no review flags either).
    blocked: dict[tuple[str, str, str], str] = {}  # key -> entry_id of a non-eligible recognition
    later: dict[tuple[str, str, str], str] = {}  # key -> entry_id of an eligible recognition
    not_eligible: set[int] = set()
    for i, e in candidates:
        if kind(e) == "recognition":
            if any(f.severity == R for f in findings[i]):
                blocked.setdefault(key(e), e.entry_id)
                not_eligible.add(i)
            else:
                later.setdefault(key(e), e.entry_id)

    # Chronological replay; on the same date a recognition comes before a settlement.
    open_items: dict[tuple[str, str, str], Decimal] = {}
    for i, e in sorted(candidates, key=lambda t: (t[1].date, kind(t[1]) != "recognition", t[0])):
        k = key(e)
        if kind(e) == "recognition":
            if i not in not_eligible:
                open_items[k] = open_items.get(k, Decimal(0)) + control_amount(e)
            continue
        amount = control_amount(e)
        if k not in open_items:
            if k in later:
                msg = (
                    f"dated before recognition {later[k]} of {e.document_ref}; "
                    "prepayments are not supported in this MVP"
                )
            elif k in blocked:
                msg = f"recognition {blocked[k]} of {e.document_ref} is not eligible for posting"
            else:
                msg = f"no open item {e.document_ref} for {e.counterparty} in this proposal"
            findings[i].append(_f(R, "open_item", msg, e))
            continue
        remaining = open_items[k]
        if amount > remaining:
            findings[i].append(
                _f(
                    R,
                    "open_item",
                    f"settles {amount} but open amount of {e.document_ref} is {remaining} "
                    f"(unexplained difference {amount - remaining})",
                    e,
                )
            )
        open_items[k] = remaining - amount


def _check_bank_claims(proposal: Proposal, context: AccountingContext) -> list[Finding]:
    """A bank balance claim must name a bank account by its exact chart-of-accounts code.

    Names or descriptions ("Alpine Bank current account", "1000 Business account") are never
    mapped to a code: the claim is an error, so submit_proposal can ask the agent to correct it.
    """
    banks = ", ".join(f'"{a.code}" ({a.name})' for a in context.accounts if a.control == "bank") or "none"
    out = []
    for i, claim in enumerate(proposal.bank_balances):
        acc = context.account(claim.account)
        if acc is None or acc.control != "bank":
            out.append(
                _f(
                    E,
                    "bank_balance",
                    (
                        f'bank_balances[{i}].account "{claim.account}" is not the code of a bank account. '
                        f"Use the exact account code only, not a name or description. Bank account codes: {banks}"
                    ),
                )
            )
    return out


def _apply_agent_flags(
    proposal: Proposal, docs: dict[str, SourceDocument], findings: list[list[Finding]]
) -> list[Finding]:
    """The agent's own uncertainty can only downgrade a status, never upgrade it."""
    index = {e.entry_id: i for i, e in enumerate(proposal.entries)}
    general: list[Finding] = []
    for i, e in enumerate(proposal.entries):
        if e.confidence == "low":
            findings[i].append(_f(R, "agent", "agent marked this entry low confidence", e))
    for issue in proposal.issues:
        for eid in issue.entry_ids:
            if eid in index:
                i = index[eid]
                findings[i].append(
                    _f(R, "agent", f"agent raised {issue.kind}: {issue.description[:160]}", proposal.entries[i])
                )
            else:
                general.append(_f(W, "agent", f"issue references unknown entry {eid}"))
        for did in issue.doc_ids:
            if did not in docs:
                general.append(_f(W, "agent", f"issue references unknown document {did}"))
    return general
