"""Unit tests: FinBalance adapter and its ingestion hook (in-memory / tmp_path data only)."""

import copy
import json
from decimal import Decimal

import pytest

from ledger_wizard import finbalance, ingestion
from ledger_wizard.domain import AccountType

pytestmark = pytest.mark.unit

RAW = {
    "record_id": "COV_X_0001",
    "industry": "healthcare_clinic",
    "difficulty_level": 1,
    "period_start": "2025-03-01",
    "period_end": "2025-03-31",
    "opening_balance": {
        "date": "2025-03-01",
        "assets": {"Cash": 100.10, "Accounts Receivable": 20.0},
        "liabilities": {"Accounts Payable": 30.0},
        "equity": {"Owner's Equity": 90.10},
    },
    "allowed_accounts": [
        "Cash",
        "Accounts Receivable",
        "Accounts Payable",
        "Owner's Equity",
        "Retained Earnings",
        "Service Revenue",
        "Office Supplies Expense",
        "Accrued Expenses",
        "Office Supplies",
    ],
    "documents": [
        {
            "doc_id": "D002",
            "doc_type": "vendor_invoice",
            "role": "posting_doc",
            "title": "Vendor Invoice",
            "date": "2025-03-02",
            "asset_path": "assets/x.pdf",
            "metadata": {"counterparty_name": "Leak"},
            "ocr_text": "VENDOR INVOICE\nTotal: $12.00",
        },
    ],
    "expected_entries": [
        {
            "doc_refs": ["D002"],
            "debit_account": "Office Supplies Expense",
            "credit_account": "Accounts Payable",
            "amount": 12.0,
            "label": "bill",
        }
    ],
    "expected_balance_sheet": {"total_assets": 120.1},
    "expected_inconsistency": False,
    "expected_inconsistency_codes": [],
    "inconsistency_reasons": [],
    "metadata": {"currency_code": "USD", "scenario_notes": "answer leak"},
}


def inputs():
    return finbalance.split_record(copy.deepcopy(RAW))[0]


def test_split_record_separates_inputs_from_gold_and_drops_leaky_fields():
    inp, gold = finbalance.split_record(RAW)
    assert set(inp) == {
        "source",
        "record_id",
        "industry",
        "currency",
        "period_start",
        "period_end",
        "opening_balance",
        "allowed_accounts",
        "documents",
    }
    assert inp["currency"] == "USD" and "COV_X_0001" in inp["source"] and "CC BY 4.0" in inp["source"]
    assert inp["documents"] == [
        {
            "doc_id": "D002",
            "doc_type": "vendor_invoice",
            "title": "Vendor Invoice",
            "date": "2025-03-02",
            "ocr_text": "VENDOR INVOICE\nTotal: $12.00",
        }
    ]
    assert "answer leak" not in json.dumps(inp) and "Leak" not in json.dumps(inp)
    assert set(gold) == {"record_id", *finbalance.GOLD_FIELDS}
    assert not set(finbalance.GOLD_FIELDS) & set(inp)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Accrued Expenses", AccountType.LIABILITY),
        ("Security Deposits Payable", AccountType.LIABILITY),
        ("Office Supplies Expense", AccountType.EXPENSE),
        ("Cost of Goods Sold", AccountType.EXPENSE),
        ("Rental Revenue", AccountType.REVENUE),
        ("Interest Income", AccountType.REVENUE),
        ("Owner's Equity", AccountType.EQUITY),
        ("Retained Earnings", AccountType.EQUITY),
        ("Share Capital", AccountType.EQUITY),
        ("Accumulated Depreciation", AccountType.ASSET),
        ("Office Supplies", AccountType.ASSET),
        ("Goodwill", None),
    ],
)
def test_classify_account(name, expected):
    assert finbalance.classify_account(name) == expected


@pytest.mark.parametrize(
    "name, kind",
    [
        ("Accounts Payable", "ap"),
        ("accounts receivable", "ar"),
        ("Cash", "bank"),
        ("Bank", "bank"),
        ("Cash at Bank", "bank"),
        ("Cash Clearing", "none"),
        ("Equipment", "none"),
    ],
)
def test_control_kind(name, kind):
    assert finbalance.control_kind(name) == kind


def test_to_scenario_builds_context_and_documents():
    s = finbalance.to_scenario(inputs(), "fb_x")
    ctx = s.context
    by_name = {a.name: a for a in ctx.accounts}
    assert [a.name for a in ctx.accounts] == RAW["allowed_accounts"]
    assert by_name["Cash"].code == "1010" and by_name["Accounts Receivable"].code == "1020"
    assert by_name["Office Supplies"].code == "1030" and by_name["Accounts Payable"].code == "2010"
    assert by_name["Accrued Expenses"].code == "2020" and by_name["Service Revenue"].code == "4010"
    assert by_name["Office Supplies Expense"].code == "6010"
    assert (by_name["Cash"].control, by_name["Accounts Payable"].control) == ("bank", "ap")
    assert ctx.opening_balances == {
        "1010": Decimal("100.1"),
        "1020": Decimal("20.0"),
        "2010": Decimal("-30.0"),
        "3010": Decimal("-90.1"),
    }
    assert ctx.currency == "USD" and str(ctx.period_end) == "2025-03-31"
    assert set(ctx.posting_rules) == {"supplier_invoice", "customer_invoice", "supplier_payment", "customer_payment"}
    assert any("opening trial balance" in p for p in ctx.policies)
    (doc,) = s.documents
    assert (doc.doc_id, doc.doc_type, doc.title, doc.text) == (
        "D002",
        "vendor_invoice",
        "Vendor Invoice",
        RAW["documents"][0]["ocr_text"],
    )
    assert doc.filename == "finbalance:COV_X_0001/D002"
    assert (s.name, s.title) == ("fb_x", "FinBalance COV_X_0001")
    assert "healthcare clinic, USD" in s.description and "unchanged" in s.description


def test_opening_section_overrides_name_heuristic():
    inp = inputs()
    inp["allowed_accounts"].append("Goodwill")
    inp["opening_balance"]["assets"]["Goodwill"] = 5
    inp["opening_balance"]["equity"]["Owner's Equity"] = 95.10
    acc = {a.name: a for a in finbalance.to_scenario(inp, "x").context.accounts}["Goodwill"]
    assert acc.type == AccountType.ASSET


def test_to_scenario_rejects_unclassifiable_account():
    inp = inputs()
    inp["allowed_accounts"].append("Goodwill")
    with pytest.raises(ValueError, match="cannot classify FinBalance account 'Goodwill'"):
        finbalance.to_scenario(inp, "x")


def test_to_scenario_rejects_opening_account_outside_allowed_list():
    inp = inputs()
    inp["opening_balance"]["assets"]["Mystery"] = 1
    with pytest.raises(ValueError, match="not in allowed_accounts"):
        finbalance.to_scenario(inp, "x")


def test_to_scenario_rejects_unbalanced_opening():
    inp = inputs()
    inp["opening_balance"]["equity"]["Owner's Equity"] = 1
    with pytest.raises(ValueError, match="do not balance"):
        finbalance.to_scenario(inp, "x")


def test_missing_opening_sections_are_allowed():
    inp = inputs()
    inp["opening_balance"] = {"date": "2025-03-01"}
    assert finbalance.to_scenario(inp, "x").context.opening_balances == {}


def write_fb_scenario(root):
    root.mkdir(parents=True)
    (root / ingestion.FINBALANCE_INPUT).write_text(json.dumps(inputs()), encoding="utf-8")
    return root


def test_load_finbalance_scenario_and_ingestion_dispatch(tmp_path, monkeypatch):
    path = write_fb_scenario(tmp_path / "fb_x")
    direct = finbalance.load_finbalance_scenario(path)
    assert direct.name == "fb_x" and direct.documents[0].doc_id == "D002"
    monkeypatch.setattr(ingestion, "SCENARIOS_DIR", tmp_path)
    assert ingestion.list_scenarios() == ["fb_x"]
    assert ingestion.load_scenario("fb_x") == direct


# ------------------------------------------------------------------- import tool


@pytest.fixture
def records_file(tmp_path):
    other = copy.deepcopy(RAW) | {"record_id": "COV_Y_0002"}
    bad = copy.deepcopy(RAW) | {"record_id": "COV_BAD_0003", "allowed_accounts": RAW["allowed_accounts"] + ["Goodwill"]}
    path = tmp_path / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (RAW, other, bad)) + "\n", encoding="utf-8")
    return path


def test_import_records_writes_inputs_and_gold_to_separate_trees(tmp_path, records_file):
    scen, gold = tmp_path / "scenarios", tmp_path / "gold"
    written = finbalance.import_records(records_file, ["COV_X_0001"], scen, gold)
    inp_path, gold_path = scen / "fb_cov_x_0001" / ingestion.FINBALANCE_INPUT, gold / "COV_X_0001.json"
    assert written == [inp_path, gold_path]
    assert json.loads(inp_path.read_text(encoding="utf-8")) == finbalance.split_record(RAW)[0]
    assert json.loads(gold_path.read_text(encoding="utf-8")) == finbalance.split_record(RAW)[1]
    assert b"\r\n" not in inp_path.read_bytes()
    assert finbalance.load_finbalance_scenario(scen / "fb_cov_x_0001").documents[0].doc_id == "D002"


def test_import_records_check_mode_reports_differences(tmp_path, records_file):
    scen, gold = tmp_path / "scenarios", tmp_path / "gold"
    assert finbalance.import_records(records_file, ["COV_X_0001"], scen, gold, check=True) == [
        scen / "fb_cov_x_0001" / ingestion.FINBALANCE_INPUT,
        gold / "COV_X_0001.json",
    ]  # nothing written yet
    assert not scen.exists()
    finbalance.import_records(records_file, ["COV_X_0001"], scen, gold)
    assert finbalance.import_records(records_file, ["COV_X_0001"], scen, gold, check=True) == []
    (gold / "COV_X_0001.json").write_text("{}", encoding="utf-8")
    assert finbalance.import_records(records_file, ["COV_X_0001"], scen, gold, check=True) == [gold / "COV_X_0001.json"]


def test_import_records_rejects_missing_and_incompatible_records(tmp_path, records_file):
    with pytest.raises(ValueError, match=r"records not found .*\['COV_NOPE'\]"):
        finbalance.import_records(records_file, ["COV_X_0001", "COV_NOPE"], tmp_path / "s", tmp_path / "g")
    with pytest.raises(ValueError, match="cannot classify"):
        finbalance.import_records(records_file, ["COV_X_0001", "COV_BAD_0003"], tmp_path / "s", tmp_path / "g")
    assert not (tmp_path / "s").exists()  # all-or-nothing: validated before writing


def test_cli_write_and_check(tmp_path, records_file, capsys):
    args = [
        str(records_file),
        "COV_X_0001",
        "COV_Y_0002",
        "--gold-dir",
        str(tmp_path / "g"),
        "--scenarios-dir",
        str(tmp_path / "s"),
    ]
    assert finbalance.main(args) == 0
    assert capsys.readouterr().out.count("wrote ") == 4
    assert finbalance.main(args + ["--check"]) == 0
    assert "OK: committed files match a fresh import" in capsys.readouterr().out
    (tmp_path / "s" / "fb_cov_y_0002" / ingestion.FINBALANCE_INPUT).unlink()
    assert finbalance.main(args + ["--check"]) == 1
    out = capsys.readouterr().out
    assert "differs: " in out and "fb_cov_y_0002" in out and "1 file(s) differ" in out


def test_cli_requires_gold_dir(records_file):
    with pytest.raises(SystemExit):
        finbalance.main([str(records_file), "COV_X_0001"])
