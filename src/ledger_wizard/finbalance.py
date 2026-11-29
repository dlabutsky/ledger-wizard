"""Minimal adapter: FinBalance benchmark records -> LedgerWizard scenarios.

Source: FinBalance (https://github.com/Devansh1105/finbalance), data licensed CC BY 4.0.

``split_record`` separates a raw record into
  * runtime inputs: exactly what a model may see (period, opening balance, allowed
    account names, documents as id/type/title/date/original OCR text, currency), and
  * gold answers: expected entries, balance sheet and inconsistency labels.
Leaky fields (document ``role``, ``asset_path``, record/document ``metadata``) are
dropped. Gold answers are stored only with the tests, never next to runtime inputs.

``to_scenario`` maps runtime inputs onto the existing domain models. It does not
extend the accounting engine: FinBalance account *names* get LedgerWizard codes and
types, and LedgerWizard's own posting rules and policies are applied. Records whose
accounts cannot be classified are rejected rather than guessed.
"""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from ledger_wizard.domain import Account, AccountingContext, AccountType, PostingRule, SourceDocument
from ledger_wizard.ingestion import FINBALANCE_INPUT, Scenario, check_opening_balances

SOURCE_URL = "https://github.com/Devansh1105/finbalance"
DOC_FIELDS = ("doc_id", "doc_type", "title", "date", "ocr_text")
GOLD_FIELDS = (
    "expected_entries",
    "expected_balance_sheet",
    "expected_inconsistency",
    "expected_inconsistency_codes",
    "inconsistency_reasons",
)

_SECTIONS = {"assets": (AccountType.ASSET, 1), "liabilities": (AccountType.LIABILITY, -1), "equity": (AccountType.EQUITY, -1)}
_CODE_BASE = {AccountType.ASSET: 1000, AccountType.LIABILITY: 2000, AccountType.EQUITY: 3000,
              AccountType.REVENUE: 4000, AccountType.EXPENSE: 6000}
_ASSET_WORDS = ("cash", "bank", "receivable", "prepaid", "equipment", "depreciation", "supplies", "inventory")

POLICIES = [
    "Opening balances are already loaded from the opening trial balance; that document creates no entries.",
    "Accrual basis: recognise expenses when a supplier/vendor invoice or bill is received, and revenue when a "
    "customer, patient or rent invoice is issued, for the period.",
    "Record exactly one journal entry per economic event; bank statements are reconciliation evidence.",
    "Do not record taxes, fees, discounts or other adjustments unless a document explicitly states them.",
    "Memos, notes and similar administrative documents do not create accounting entries.",
    "Supplier and customer balances are tracked per counterparty and invoice/document number (document_ref).",
]
POSTING_RULES = {
    "supplier_invoice": PostingRule(kind="recognition", debit=["expense"], credit=["ap"]),
    "customer_invoice": PostingRule(kind="recognition", debit=["ar"], credit=["revenue"]),
    "supplier_payment": PostingRule(kind="settlement", debit=["ap"], credit=["bank"]),
    "customer_payment": PostingRule(kind="settlement", debit=["bank"], credit=["ar"]),
}


def split_record(record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(runtime inputs, gold answers) for one raw FinBalance record."""
    inputs = {
        "source": f"{SOURCE_URL} record {record['record_id']} (CC BY 4.0)",
        "record_id": record["record_id"],
        "industry": record["industry"],
        "currency": record["metadata"]["currency_code"],
        "period_start": record["period_start"],
        "period_end": record["period_end"],
        "opening_balance": record["opening_balance"],
        "allowed_accounts": record["allowed_accounts"],
        "documents": [{k: d[k] for k in DOC_FIELDS} for d in record["documents"]],
    }
    gold = {"record_id": record["record_id"], **{k: record[k] for k in GOLD_FIELDS}}
    return inputs, gold


def classify_account(name: str) -> AccountType | None:
    n = name.strip().casefold()
    if n.startswith("accrued") or n.endswith("payable"):
        return AccountType.LIABILITY
    if n.endswith(("expense", "expenses")) or n.startswith("cost of"):
        return AccountType.EXPENSE
    if n.endswith(("revenue", "income", "sales")):
        return AccountType.REVENUE
    if "equity" in n or "retained earnings" in n or "capital" in n:
        return AccountType.EQUITY
    if any(w in n for w in _ASSET_WORDS):
        return AccountType.ASSET
    return None


def control_kind(name: str) -> str:
    n = name.strip().casefold()
    if n == "accounts payable":
        return "ap"
    if n == "accounts receivable":
        return "ar"
    if n in ("cash", "bank") or n.startswith("cash at"):
        return "bank"
    return "none"


def to_scenario(inputs: dict[str, Any], name: str) -> Scenario:
    opening = inputs["opening_balance"]
    section_of = {acc: sec for sec in _SECTIONS for acc in opening.get(sec, {})}
    unknown_opening = set(section_of) - set(inputs["allowed_accounts"])
    if unknown_opening:
        raise ValueError(f"opening balances for accounts not in allowed_accounts: {sorted(unknown_opening)}")

    accounts, codes, counters = [], {}, dict.fromkeys(_CODE_BASE, 0)
    for acc_name in inputs["allowed_accounts"]:
        acc_type = _SECTIONS[section_of[acc_name]][0] if acc_name in section_of else classify_account(acc_name)
        if acc_type is None:
            raise ValueError(f"cannot classify FinBalance account {acc_name!r}")
        counters[acc_type] += 1
        codes[acc_name] = str(_CODE_BASE[acc_type] + 10 * counters[acc_type])
        accounts.append(Account(code=codes[acc_name], name=acc_name, type=acc_type, control=control_kind(acc_name)))

    opening_balances = {
        codes[acc]: _SECTIONS[sec][1] * Decimal(str(amount))
        for sec in _SECTIONS for acc, amount in opening.get(sec, {}).items()
    }
    context = AccountingContext(
        company=f"FinBalance {inputs['record_id']} ({inputs['industry'].replace('_', ' ')})",
        currency=inputs["currency"],
        period_start=dt.date.fromisoformat(inputs["period_start"]),
        period_end=dt.date.fromisoformat(inputs["period_end"]),
        accounts=accounts,
        opening_balances=opening_balances,
        policies=POLICIES,
        posting_rules=POSTING_RULES,
    )
    check_opening_balances(context)
    documents = [
        SourceDocument(
            doc_id=d["doc_id"],
            filename=f"finbalance:{inputs['record_id']}/{d['doc_id']}",
            doc_type=d["doc_type"],
            title=d["title"],
            text=d["ocr_text"],
        )
        for d in inputs["documents"]
    ]
    return Scenario(
        name=name,
        title=f"FinBalance {inputs['record_id']}",
        description=(
            f"Original FinBalance coverage record ({inputs['industry'].replace('_', ' ')}, {inputs['currency']}). "
            f"Document text unchanged; source: {inputs['source']}. Chart codes and posting rules added by the adapter."
        ),
        context=context,
        documents=documents,
    )


def load_finbalance_scenario(path: Path) -> Scenario:
    inputs = json.loads((path / FINBALANCE_INPUT).read_text(encoding="utf-8"))
    return to_scenario(inputs, path.name)
