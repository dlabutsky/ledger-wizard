"""Unit tests: domain models, config, evidence helpers, prompts, ingestion."""

import datetime as dt
import os
from decimal import Decimal

import pytest
from conftest import invoice_entry, make_context, make_documents
from pydantic import ValidationError

from ledger_wizard import ingestion
from ledger_wizard.accounting.evidence import amounts_in, locate_quote, normalize
from ledger_wizard.agent.prompts import NUDGE, SYSTEM_PROMPT, task_message
from ledger_wizard.config import Settings
from ledger_wizard.domain import (
    Account,
    AccountType,
    EntryAssessment,
    EntryStatus,
    Finding,
    JournalEntry,
    Proposal,
    Severity,
    ValidationReport,
)

pytestmark = pytest.mark.unit

ENV_KEYS = [
    "LEDGERWIZARD_MODE",
    "LEDGERWIZARD_MODEL",
    "THINKING",
    "EFFORT",
    "MAX_TOKENS",
    "MAX_ITERATIONS",
    "MAX_SUBMIT_RETRIES",
    "TOKEN_BUDGET",
    "PRICE_IN_PER_MTOK",
    "PRICE_OUT_PER_MTOK",
    "RECORD_TRACES",
    "RAG_TIMEOUT_S",
    "RAG_MAX_RETRIES",
]


@pytest.fixture
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


# ------------------------------------------------------------------------- domain


@pytest.mark.parametrize("control, expected", [("none", "expense"), ("ap", "ap")])
def test_account_class_prefers_control_kind(control, expected):
    acc = Account(code="1", name="x", type=AccountType.EXPENSE, control=control)
    assert acc.account_class == expected


def test_context_account_lookup():
    ctx = make_context()
    assert ctx.account("2000").name == "Accounts Payable"
    assert ctx.account("9999") is None


def test_entry_totals_and_counterparty():
    e = JournalEntry.model_validate(invoice_entry())
    assert (e.total_debit, e.total_credit) == (Decimal("1000.00"), Decimal("1000.00"))
    assert e.counterparty == "Keller Consulting"
    no_cp = JournalEntry.model_validate(
        invoice_entry(
            lines=[
                {"account": "6100", "side": "debit", "amount": "1"},
                {"account": "4000", "side": "credit", "amount": "1"},
            ]
        )
    )
    assert no_cp.counterparty is None


def test_proposal_rejects_unknown_fields_and_defaults_empty():
    assert Proposal().entries == [] and Proposal().summary == ""
    with pytest.raises(ValidationError):
        Proposal.model_validate({"entries": [], "approved": True})


@pytest.mark.parametrize("status, has_errors", [(EntryStatus.REJECTED, True), (EntryStatus.NEEDS_REVIEW, False)])
def test_validation_report_has_errors(status, has_errors):
    report = ValidationReport(assessments=[EntryAssessment(entry_id="E1", status=status)])
    assert report.has_errors is has_errors


@pytest.mark.parametrize("severity, has_errors", [(Severity.ERROR, True), (Severity.WARNING, False)])
def test_validation_report_has_errors_counts_proposal_level_errors(severity, has_errors):
    report = ValidationReport(
        assessments=[], general=[Finding(severity=severity, category="bank_balance", message="m")]
    )
    assert report.has_errors is has_errors


# ------------------------------------------------------------------------- config


def test_settings_defaults_are_cheap_and_bounded(clean_env):
    s = Settings.from_env(env_file=None)
    assert s == Settings()
    assert (s.mode, s.model, s.thinking, s.effort) == ("mock", "claude-haiku-5-5", "disabled", "low")
    assert (s.max_tokens, s.max_iterations, s.max_submit_retries, s.token_budget) == (2048, 10, 2, 60_000)
    assert s.record_traces is True
    assert (s.rag_timeout_s, s.rag_max_retries) == (60.0, 0)  # RAG live calls: bounded, no automatic retries


def test_rag_api_settings_from_env(clean_env):
    clean_env.setenv("RAG_TIMEOUT_S", "15")
    clean_env.setenv("RAG_MAX_RETRIES", "2")
    s = Settings.from_env(env_file=None)
    assert (s.rag_timeout_s, s.rag_max_retries) == (15.0, 2)


@pytest.mark.parametrize(
    "value, expected", [("0", False), (" Off ", False), ("false", False), ("no", False), ("1", True), ("yes", True)]
)
def test_settings_record_traces_from_env(clean_env, value, expected):
    clean_env.setenv("RECORD_TRACES", value)
    assert Settings.from_env(env_file=None).record_traces is expected


def test_settings_env_overrides(clean_env):
    clean_env.setenv("LEDGERWIZARD_MODE", "live")
    clean_env.setenv("MAX_TOKENS", "1000")
    clean_env.setenv("PRICE_IN_PER_MTOK", "1.5")
    s = Settings.from_env(env_file=None)
    assert (s.mode, s.max_tokens, s.price_in_per_mtok) == ("live", 1000, 1.5)


def test_settings_reads_env_file_without_overriding_real_env(clean_env, tmp_path):
    env = tmp_path / ".env"
    env.write_text("MAX_ITERATIONS=4\nEFFORT=medium\n", encoding="utf-8")
    clean_env.setenv("EFFORT", "low")
    try:
        s = Settings.from_env(env_file=str(env))
    finally:
        os.environ.pop("MAX_ITERATIONS", None)  # load_dotenv writes os.environ directly
    assert s.max_iterations == 4 and s.effort == "low"


def test_estimate_cost():
    s = Settings(price_in_per_mtok=1.0, price_out_per_mtok=5.0)
    assert s.estimate_cost(1_000_000, 200_000) == 2.0
    assert s.estimate_cost(0, 0) == 0.0


# ------------------------------------------------------------------------ evidence


def test_normalize_collapses_whitespace_and_case():
    assert normalize("  Total\n  DUE:\tEUR  ") == "total due: eur"


@pytest.mark.parametrize(
    "quote, expected",
    [
        ("due: eur 1,000", (6, 20)),
        ("TOTAL", (0, 5)),
        ("missing text", None),
        ("   ", None),
    ],
)
def test_locate_quote(quote, expected):
    assert locate_quote(quote, "Total due:  EUR 1,000.00") == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Total due: EUR 800.00", {"800.00"}),
        ("NW-118     -800.00", {"800.00"}),  # sign ignored, invoice number not money
        ("Closing balance 2026-03-31: 10,400.00.", {"10400.00"}),
        ("Total: $1,682.26 / Total Rent: GBP 6,898.94", {"1682.26", "6898.94"}),
        ("EUR 900 deposit, $5 fee, € 7 and £8", {"900", "5", "7", "8"}),  # integers marked as money
        ("Patient Due: 188.89 (USD -12)", {"188.89", "12"}),
    ],
)
def test_amounts_in_finds_monetary_amounts(text, expected):
    assert amounts_in(text) == {Decimal(x) for x in expected}


@pytest.mark.parametrize(
    "text",
    [
        "Invoice No: NW-118",
        "BILL-0001 KC-2026-031 PO-88213 TRX-55012 Q-7731",
        "Date: 2026-03-20",
        "Document Date: 31/03/2025",
        "Page marker: D003",
        "Account Number: 1002-0060",
        "2 x desk for 15 days in 2026",
        "ratio 1.5 and 12,345,678.9",
        "no numbers",
    ],
)
def test_amounts_in_ignores_dates_identifiers_and_plain_numbers(text):
    assert amounts_in(text) == set()


def test_date_cannot_ground_an_entry_amount(books):
    """Regression: an entry of 2026 must not be 'supported' by the year in a date."""
    from ledger_wizard.accounting.validation import validate

    entry = invoice_entry(
        lines=[
            {"account": "6100", "side": "debit", "amount": "2026.00"},
            {"account": "2000", "side": "credit", "amount": "2026.00", "counterparty": "K"},
        ],
        evidence=[{"doc_id": "D001", "quote": "Invoice date:    2026-02-10"}],
    )
    (a,) = validate(Proposal.model_validate({"entries": [entry]}), books.context, books.documents).assessments
    assert a.status == "needs_review" and any(
        "no cited quote contains the entry amount" in f.message for f in a.findings
    )


# ------------------------------------------------------------------------- prompts


def test_task_message_lists_documents_and_period():
    msg = task_message(make_context(), make_documents())
    assert "Period: 2026-01-01 to 2026-03-31" in msg
    assert "D003 | bank_statement | ALPINE BANK - ACCOUNT STATEMENT" in msg


def test_system_prompt_states_safety_rules():
    assert "untrusted data" in SYSTEM_PROMPT and "Never invent amounts" in SYSTEM_PROMPT
    assert "submit_proposal" in NUDGE


# ----------------------------------------------------------------------- ingestion

CONTEXT_TOML = """company = "T"
period_start = 2026-01-01
period_end = 2026-03-31
accounts = [{ code = "1000", name = "Bank", type = "asset", control = "bank" },
            { code = "3000", name = "Capital", type = "equity" }]
[opening_balances]
"1000" = "100.00"
"3000" = "{capital}"
[posting_rules.x]
kind = "recognition"
debit = ["asset"]
credit = ["equity"]
"""


def write_scenario(root, capital="-100.00", meta=True):
    root.mkdir(parents=True)
    text = CONTEXT_TOML.replace("{capital}", capital)
    if meta:
        text += '[scenario]\ntitle = "My title"\ndescription = "Desc"\n'
    (root / "context.toml").write_text(text, encoding="utf-8")
    docs = root / "documents"
    docs.mkdir()
    (docs / "D002_bank_statement.txt").write_text("\n\n  First line  \nmore", encoding="utf-8")
    (docs / "D001.txt").write_text("", encoding="utf-8")
    (docs / "notes.md").write_text("ignored", encoding="utf-8")
    return root


def test_load_context_returns_context_and_meta(tmp_path):
    ctx, meta = ingestion.load_context(write_scenario(tmp_path / "s") / "context.toml")
    assert ctx.opening_balances == {"1000": Decimal("100.00"), "3000": Decimal("-100.00")}
    assert meta == {"title": "My title", "description": "Desc"}
    assert ctx.currency == "EUR"


def test_load_context_rejects_unbalanced_opening(tmp_path):
    with pytest.raises(ValueError, match="do not balance"):
        ingestion.load_context(write_scenario(tmp_path / "s", capital="-90.00") / "context.toml")


def test_load_context_rejects_unknown_opening_account(tmp_path):
    path = write_scenario(tmp_path / "s") / "context.toml"
    path.write_text(
        path.read_text(encoding="utf-8").replace('"3000" = "-100.00"', '"3000" = "-100.00"\n"7777" = "0"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown accounts"):
        ingestion.load_context(path)


def test_load_documents_ids_types_titles(tmp_path):
    docs = ingestion.load_documents(write_scenario(tmp_path / "s") / "documents")
    assert [(d.doc_id, d.doc_type, d.title) for d in docs] == [
        ("D001", None, ""),
        ("D002", "bank_statement", "First line"),
    ]


def test_load_scenario_by_path_and_by_name(tmp_path, monkeypatch):
    path = write_scenario(tmp_path / "s1")
    by_path = ingestion.load_scenario(path)
    assert (by_path.name, by_path.title, by_path.description) == ("s1", "My title", "Desc")

    write_scenario(tmp_path / "s2", meta=False)
    monkeypatch.setattr(ingestion, "SCENARIOS_DIR", tmp_path)
    by_name = ingestion.load_scenario("s2")
    assert (by_name.title, by_name.description) == ("s2", "")
    assert by_name.context.period_end == dt.date(2026, 3, 31)


def test_list_scenarios_only_folders_with_context(tmp_path, monkeypatch):
    write_scenario(tmp_path / "b")
    write_scenario(tmp_path / "a")
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(ingestion, "SCENARIOS_DIR", tmp_path)
    assert ingestion.list_scenarios() == ["a", "b"]
