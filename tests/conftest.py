import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from ledger_wizard import workflow
from ledger_wizard.domain import (
    Account,
    AccountingContext,
    AccountType,
    JournalEntry,
    PostingRule,
    Proposal,
    SourceDocument,
)
from ledger_wizard.ingestion import load_scenario
from ledger_wizard.retrieval.search import Retrieval, RetrievalSettings

pytest_plugins = ["marker_policy", "pytester", "rag_support", "mcp_support", "eval_support", "ui_support"]

EXPECTED_DIR = Path(__file__).parent / "expected"
SCENARIOS = ["a_normal", "b_duplicate", "c_inconsistent"]


def load_expected(name: str) -> tuple[Proposal, dict]:
    """Gold outcomes: integration tests only."""
    raw = json.loads((EXPECTED_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return Proposal.model_validate(raw["proposal"]), raw["expected"]


@pytest.fixture
def scenario_b():
    """Scenario B loaded from disk (integration tests)."""
    return load_scenario("b_duplicate")


# ------------------------------------------------------------ in-memory unit data

UNIT_INVOICE = """KELLER CONSULTING
INVOICE
Invoice No:      KC-2026-031
Invoice date:    2026-02-10
Description                                   Amount (EUR)
Strategy consulting workshop (2 days)             1,000.00

Total due: EUR 1,000.00
"""
UNIT_CONFIRMATION = """ALPINE BANK - PAYMENT CONFIRMATION
Payment order:      PO-88213
Execution date:     2026-02-25
Beneficiary:        Keller Consulting
Amount:             EUR 1,000.00
Remittance info:    Invoice KC-2026-031
"""
UNIT_STATEMENT = """ALPINE BANK - ACCOUNT STATEMENT
Opening balance 2026-02-01: 5,000.00

Date        Reference   Description                                  Amount
2026-02-25  TRX-40877   SEPA transfer Keller Consulting PO-88213   -1,000.00

Closing balance 2026-02-28: 4,000.00
"""


def make_context(**overrides) -> AccountingContext:
    """Small Q1 2026 EUR company: Bank 5,000 / Share capital 5,000."""
    accounts = [
        Account(code="1000", name="Bank", type=AccountType.ASSET, control="bank"),
        Account(code="1100", name="Accounts Receivable", type=AccountType.ASSET, control="ar"),
        Account(code="1500", name="Equipment", type=AccountType.ASSET),
        Account(code="2000", name="Accounts Payable", type=AccountType.LIABILITY, control="ap"),
        Account(code="3000", name="Share Capital", type=AccountType.EQUITY),
        Account(code="4000", name="Service Revenue", type=AccountType.REVENUE),
        Account(code="6100", name="Consulting Expense", type=AccountType.EXPENSE),
    ]
    rules = {
        "supplier_invoice": PostingRule(kind="recognition", debit=["expense"], credit=["ap"]),
        "customer_invoice": PostingRule(kind="recognition", debit=["ar"], credit=["revenue"]),
        "supplier_payment": PostingRule(kind="settlement", debit=["ap"], credit=["bank"]),
        "customer_payment": PostingRule(kind="settlement", debit=["bank"], credit=["ar"]),
    }
    data = dict(
        company="Test GmbH",
        currency="EUR",
        period_start=dt.date(2026, 1, 1),
        period_end=dt.date(2026, 3, 31),
        accounts=accounts,
        opening_balances={"1000": Decimal("5000.00"), "3000": Decimal("-5000.00")},
        policies=["One entry per economic event."],
        posting_rules=rules,
    )
    data.update(overrides)
    return AccountingContext(**data)


def make_documents() -> list[SourceDocument]:
    return [
        SourceDocument(
            doc_id="D001",
            filename="D001_supplier_invoice.txt",
            doc_type="supplier_invoice",
            title="KELLER CONSULTING",
            text=UNIT_INVOICE,
        ),
        SourceDocument(
            doc_id="D002",
            filename="D002_payment_confirmation.txt",
            doc_type="payment_confirmation",
            title="ALPINE BANK - PAYMENT CONFIRMATION",
            text=UNIT_CONFIRMATION,
        ),
        SourceDocument(
            doc_id="D003",
            filename="D003_bank_statement.txt",
            doc_type="bank_statement",
            title="ALPINE BANK - ACCOUNT STATEMENT",
            text=UNIT_STATEMENT,
        ),
    ]


@pytest.fixture
def books():
    """In-memory context + documents for unit tests (no files)."""
    return SimpleNamespace(context=make_context(), documents=make_documents())


def invoice_entry(**kw) -> dict:
    e = {
        "entry_id": "E1",
        "date": "2026-02-10",
        "description": "Keller invoice",
        "event_type": "supplier_invoice",
        "document_ref": "KC-2026-031",
        "lines": [
            {"account": "6100", "side": "debit", "amount": "1000.00"},
            {"account": "2000", "side": "credit", "amount": "1000.00", "counterparty": "Keller Consulting"},
        ],
        "evidence": [{"doc_id": "D001", "quote": "Total due: EUR 1,000.00"}],
    }
    return e | kw


def payment_entry(amount="1000.00", **kw) -> dict:
    e = {
        "entry_id": "E2",
        "date": "2026-02-25",
        "description": "Keller payment",
        "event_type": "supplier_payment",
        "document_ref": "KC-2026-031",
        "payment_ref": "PO-88213",
        "lines": [
            {"account": "2000", "side": "debit", "amount": amount, "counterparty": "Keller Consulting"},
            {"account": "1000", "side": "credit", "amount": amount},
        ],
        "evidence": [
            {"doc_id": "D003", "quote": "2026-02-25 TRX-40877 SEPA transfer Keller Consulting PO-88213 -1,000.00"}
        ],
    }
    return e | kw


def bank_claim(balance="4000.00", quote="Closing balance 2026-02-28: 4,000.00", date="2026-02-28") -> dict:
    return {"account": "1000", "date": date, "balance": balance, "evidence": {"doc_id": "D003", "quote": quote}}


def good_proposal_dict() -> dict:
    return {"entries": [invoice_entry(), payment_entry()], "issues": [], "bank_balances": [bank_claim()], "summary": ""}


def simple_entry(dr_acc, cr_acc, amount, date="2026-02-10", dr_amount=None, entry_id="X") -> JournalEntry:
    return JournalEntry.model_validate(
        {
            "entry_id": entry_id,
            "date": date,
            "description": "",
            "event_type": "supplier_invoice",
            "document_ref": "R",
            "evidence": [],
            "lines": [
                {"account": dr_acc, "side": "debit", "amount": dr_amount or amount},
                {"account": cr_acc, "side": "credit", "amount": amount, "counterparty": "C"},
            ],
        }
    )


# ------------------------------------------------------------- retrieval test doubles


class FakeEmbedder:
    """Deterministic, offline stand-in for BgeEmbedder.

    Tokens are whitespace-separated words (spans = real character offsets); +2 for [CLS]/[SEP].
    Vectors are normalized hashed bags of lower-cased words, so texts sharing words score higher.
    """

    model_name = "fake-bge"
    max_tokens = 512

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.passage_calls = 0

    def token_spans(self, text):
        import re

        return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

    def count_tokens(self, text):
        return len(self.token_spans(text)) + 2

    def _vector(self, text):
        import hashlib
        import math
        import re

        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v] if any(v) else [1.0] + [0.0] * (self.dim - 1)

    def embed_passages(self, texts):
        self.passage_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, query):
        return self._vector(query)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


RETRIEVAL_KEYS = ("mode", "top_k", "candidates", "rrf_k", "chunking", "collection")


def retrieval_from(kw: dict, client="qdrant", embedder="embedder", reranker=None) -> Retrieval:
    """Pop a test's retrieval options (``reranker`` and the ``RetrievalSettings`` fields) into a ``Retrieval``."""
    settings = RetrievalSettings(**{k: kw.pop(k) for k in RETRIEVAL_KEYS if k in kw})
    return Retrieval(client, embedder, kw.pop("reranker", reranker), settings)


@pytest.fixture
def scenario(books):
    return SimpleNamespace(name="unit", context=books.context, documents=books.documents)


def submit_script(raw):
    return [
        {
            "content": [{"type": "tool_use", "id": "t1", "name": "submit_proposal", "input": raw}],
            "usage": {"input_tokens": 900, "output_tokens": 300},
        }
    ]


@pytest.fixture
def trace_dir(monkeypatch, tmp_path, scenario):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(workflow, "load_scenario", lambda name: scenario)
    return tmp_path
