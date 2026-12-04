"""Unit tests for the Streamlit presentation layer with `streamlit` mocked.

Pure row builders are tested with real values; render functions are tested by
asserting which Streamlit elements receive which content. The real Streamlit
runtime is exercised separately by the `ui` AppTest tests.
"""

import datetime as dt
import runpy
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from conftest import good_proposal_dict, invoice_entry
from ui_support import fake_streamlit, patch_ui, texts

import app
from ledger_wizard import ingestion, workflow
from ledger_wizard.accounting.ledger import LedgerAccount, LedgerRow, TrialBalance, TrialBalanceRow
from ledger_wizard.accounting.statements import BankReconciliation
from ledger_wizard.agent.loop import AgentRun, ModelCallRecord, ToolCallRecord
from ledger_wizard.config import Settings
from ledger_wizard.domain import (
    EntryAssessment,
    EntryStatus,
    Finding,
    JournalEntry,
    Proposal,
    ResolvedEvidence,
    Severity,
)
from ledger_wizard.traces import ReplayReport
from ledger_wizard.ui import accounting as accounting_ui
from ledger_wizard.ui import common as common_ui

pytestmark = pytest.mark.unit
APP_PATH = Path(__file__).parents[1] / "app.py"


@pytest.fixture
def st(monkeypatch):
    fake = fake_streamlit()
    patch_ui(monkeypatch, st=fake)
    return fake


@pytest.fixture
def result(scenario_unit):
    return workflow.build_result(
        scenario_unit,
        AgentRun(
            mode="mock",
            model="m",
            termination="completed",
            accepted=True,
            proposal=Proposal.model_validate(good_proposal_dict()),
        ),
    )


@pytest.fixture
def scenario_unit(books):
    return SimpleNamespace(
        name="unit",
        title="Unit title",
        description="Unit description",
        context=books.context,
        documents=books.documents,
    )


# --------------------------------------------------------------------- pure helpers


@pytest.mark.parametrize("value, expected", [(None, "—"), (Decimal("1234.5"), "1,234.50"), (Decimal("-3"), "-3.00")])
def test_fmt(value, expected):
    assert common_ui.fmt(value) == expected


@pytest.mark.parametrize(
    "status, expected",
    [("validated", ":green[**validated**]"), ("rejected", ":red[**rejected**]"), ("odd", ":gray[**odd**]")],
)
def test_badge(status, expected):
    assert accounting_ui.badge(status) == expected


def test_amount_or_blank():
    assert accounting_ui.amount_or_blank(Decimal("0")) == "" and accounting_ui.amount_or_blank(Decimal("2")) == "2.00"


def test_opening_rows(books):
    assert accounting_ui.opening_rows(books.context) == [
        {"Account": "1000 Bank", "Balance": "5,000.00"},
        {"Account": "3000 Share Capital", "Balance": "-5,000.00"},
    ]


def test_entry_line_rows_marks_unknown_accounts(books):
    e = JournalEntry.model_validate(
        invoice_entry(
            lines=[
                {"account": "6100", "side": "debit", "amount": "10"},
                {"account": "9999", "side": "credit", "amount": "10", "counterparty": "K"},
            ]
        )
    )
    assert accounting_ui.entry_line_rows(e, books.context) == [
        {"Account": "6100 Consulting Expense", "Debit": "10.00", "Credit": "", "Counterparty": ""},
        {"Account": "9999 (unknown)", "Debit": "", "Credit": "10.00", "Counterparty": "K"},
    ]


def test_evidence_lines_mark_verified_quotes():
    e = JournalEntry.model_validate(
        invoice_entry(evidence=[{"doc_id": "D001", "quote": "found"}, {"doc_id": "D002", "quote": "missing"}])
    )
    a = EntryAssessment(
        entry_id="E1",
        status=EntryStatus.REJECTED,
        evidence=[ResolvedEvidence(doc_id="D001", quote="found", start=0, end=5, contains_amount=False)],
    )
    assert accounting_ui.evidence_lines(e, a) == ["✅ **D001**: “found”", "❌ **D002**: “missing”"]


def test_statement_row_builders(result):
    assert accounting_ui.recon_rows(result.bank_reconciliation)[0] == {
        "Account": "1000",
        "Date": "2026-02-28",
        "Bank statement (source document)": "4,000.00",
        "Provisional ledger": "4,000.00",
        "Unreconciled difference": "0.00",
        "Status": "reconciled",
        "Note": "",
    }
    pnl = accounting_ui.pnl_rows(result.profit_and_loss, "EUR")
    assert pnl[0] == {"Line": "Total revenue", "EUR": "0.00"}
    assert {"Line": "6100 Consulting Expense", "EUR": "-1,000.00"} in pnl and pnl[-1]["EUR"] == "-1,000.00"
    bs = accounting_ui.bs_rows(result.balance_sheet, "EUR")
    assert {"Line": "Current period result", "EUR": "-1,000.00"} in bs and bs[-1] == {
        "Line": "Total equity",
        "EUR": "4,000.00",
    }
    tb = accounting_ui.tb_rows(result.trial_balance)
    assert {"Account": "1000 Bank", "Debit": "4,000.00", "Credit": ""} in tb
    assert tb[-1] == {"Account": "Total", "Debit": "5,000.00", "Credit": "5,000.00"}


def test_recon_rows_show_unknown_ledger_balance_as_dash_not_zero():
    """Live-run regression: an unverified claim on an invalid account displayed a provisional ledger of 0.00."""
    rec = BankReconciliation(
        account="Alpine Bank business current account (EUR)",
        date=dt.date(2026, 3, 31),
        statement_balance=Decimal("10400.00"),
        ledger_balance=None,
        difference=None,
        status="unverified",
        doc_id="D003",
        note="not a bank account code",
    )
    (row,) = accounting_ui.recon_rows([rec])
    assert row["Provisional ledger"] == "—" and row["Unreconciled difference"] == "—"
    assert row["Bank statement (source document)"] == "10,400.00"


def test_statement_row_builders_with_revenue():
    pnl = SimpleNamespace(
        revenue=[SimpleNamespace(code="4000", name="Rev", amount=Decimal("5"))],
        expenses=[],
        total_revenue=Decimal("5"),
        total_expenses=Decimal("0"),
        net_income=Decimal("5"),
    )
    assert accounting_ui.pnl_rows(pnl, "EUR")[0] == {"Line": "4000 Rev", "EUR": "5.00"}


@pytest.mark.parametrize("currency", ["EUR", "USD", "GBP"])
def test_statement_tables_use_the_scenario_reporting_currency(result, currency):
    """Audit A1: USD and GBP scenarios were labelled EUR. Every amount column carries the scenario currency."""
    for rows in (
        accounting_ui.pnl_rows(result.profit_and_loss, currency),
        accounting_ui.bs_rows(result.balance_sheet, currency),
    ):
        assert rows and all(set(r) == {"Line", currency} for r in rows)


def test_rendered_statement_tables_carry_a_non_eur_currency(st, result):
    app.render_statements(result, "GBP")
    tables = [c.args[0] for c in st.dataframe.call_args_list]
    statement_tables = [rows for rows in tables if rows and "Line" in rows[0]]
    assert len(statement_tables) == 2 and all(set(r) == {"Line", "GBP"} for rows in statement_tables for r in rows)


def test_ledger_rows():
    acc = LedgerAccount(
        code="1000",
        name="Bank",
        opening=Decimal("5"),
        closing=Decimal("4"),
        rows=[
            LedgerRow(
                date=dt.date(2026, 2, 1),
                entry_id="E2",
                description="pay",
                debit=Decimal("0"),
                credit=Decimal("1"),
                balance=Decimal("4"),
            )
        ],
    )
    assert accounting_ui.ledger_rows(acc) == [
        {"Date": "2026-02-01", "Entry": "E2", "Description": "pay", "Debit": "", "Credit": "1.00", "Balance": "4.00"}
    ]


# ------------------------------------------------------------------- render functions


@pytest.fixture
def no_traces(monkeypatch):
    seen = []
    patch_ui(monkeypatch, list_traces=lambda directory, scenario: seen.append((directory, scenario)) or [])
    return seen


def test_render_sidebar_returns_choice_and_formats_titles(st, scenario_unit, no_traces, monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    st.radio.return_value, st.button.return_value = "unit", True
    assert app.render_sidebar(Settings(), ["unit"], {"unit": scenario_unit}) == ("unit", True, None)
    assert st.radio.call_args.kwargs["format_func"]("unit") == "Unit title"
    assert "max_tokens 2048" in texts(st.caption) and "`claude-haiku-5-5`" in texts(st.markdown)
    assert no_traces == [(tmp_path, "unit")] and "No recorded traces" in texts(st.caption)
    st.selectbox.assert_not_called()


@pytest.mark.parametrize("replay_clicked", [True, False])
def test_render_sidebar_offers_recorded_traces(st, scenario_unit, monkeypatch, replay_clicked):
    traces = [Path("2026-11-30T10-00-00_unit_live.json"), Path("2026-11-29T09-00-00_unit_live.json")]
    patch_ui(monkeypatch, list_traces=lambda directory, scenario: traces)
    st.radio.return_value, st.selectbox.return_value = "unit", traces[1]
    st.button.side_effect = [False, replay_clicked]  # run, replay
    name, run_clicked, replay_path = app.render_sidebar(Settings(), ["unit"], {"unit": scenario_unit})
    assert (name, run_clicked, replay_path) == ("unit", False, traces[1] if replay_clicked else None)
    label, options = st.selectbox.call_args.args
    assert label == "Recorded trace" and options == traces
    assert st.selectbox.call_args.kwargs["format_func"](traces[0]) == "2026-11-30T10-00-00_unit_live.json"
    assert "no API call" in st.button.call_args.args[0]


@pytest.mark.parametrize("mode, element, label", [("mock", "info", "MOCK MODE"), ("live", "error", "LIVE MODE")])
def test_render_mode_banner(st, mode, element, label):
    app.render_mode_banner(Settings(mode=mode))
    assert label in texts(getattr(st, element))


def test_render_inputs_shows_documents_and_context(st, scenario_unit):
    app.render_inputs(scenario_unit)
    assert scenario_unit.documents[2].text in texts(st.code)
    assert "**Test GmbH** · EUR" in texts(st.markdown)
    assert st.dataframe.call_count == 3


def run_record(**kw):
    base = dict(
        mode="mock",
        model="m",
        termination="completed",
        api_calls=2,
        input_tokens=1500,
        output_tokens=20,
        est_cost_usd=0.00016,
        tool_calls=[
            ToolCallRecord(
                iteration=1, name="read_documents", input={"doc_ids": ["D1"]}, output="text", is_error=False
            ),
            ToolCallRecord(iteration=2, name="submit_proposal", input={}, output="REJECTED.", is_error=True),
        ],
    )
    return AgentRun(**(base | kw))


def test_render_run_mock_with_timeline(st):
    app.render_run(run_record(model_text=["hello"]))
    assert "Scripted mock run" in texts(st.caption)
    assert "> hello" in texts(st.markdown)
    titles = texts(st.expander)
    assert "✅ #1 · iteration 1 · `read_documents`" in titles and "❌ #2 · iteration 2 · `submit_proposal`" in titles
    assert [c.kwargs["expanded"] for c in st.json.call_args_list] == [True, False]
    st.error.assert_not_called()


def test_render_run_live_with_error_and_no_text(st):
    app.render_run(run_record(mode="live", error="APIError: x", tool_calls=[]))
    st.error.assert_called_once_with("APIError: x")
    assert "Scripted mock run" not in texts(st.caption) and "Replay:" not in texts(st.caption)
    assert "Started — · duration 0 ms · model call latency (ms): —" in texts(st.caption)
    st.json.assert_not_called()


def test_render_run_replay_shows_recorded_usage_note_and_timing(st):
    calls = [
        ModelCallRecord(iteration=1, latency_ms=812.4, response={}),
        ModelCallRecord(iteration=2, latency_ms=1430.0, response={}),
    ]
    app.render_run(
        run_record(mode="replay", started_at="2026-11-30T10:00:00+00:00", duration_ms=2300.2, model_calls=calls)
    )
    captions = texts(st.caption)
    assert "Replay: token counts and cost are those recorded in the original run" in captions
    assert "Started 2026-11-30T10:00:00+00:00 · duration 2,300 ms · model call latency (ms): 812, 1,430" in captions


def replay_report(**kw):
    base = dict(
        trace=str(Path("traces") / "2026-11-30T10-00-00_unit_live.json"),
        recorded_at="2026-11-30T10:00:00+00:00",
        recorded_mode="live",
        recorded_model="claude-haiku-5-5",
        differences=[],
        compatibility=[],
    )
    return ReplayReport(**(base | kw))


def test_render_trace_info_nothing_for_unrecorded_run(st, result):
    app.render_trace_info(result)
    st.caption.assert_not_called()
    st.info.assert_not_called()


def test_render_trace_info_recorded_live_run(st, result):
    result.trace_path = "C:/x/traces/t.json"
    app.render_trace_info(result)
    assert "Trace recorded (outside Git): `C:/x/traces/t.json`" in texts(st.caption)
    st.info.assert_not_called()


def test_render_trace_info_identical_replay(st, result):
    result.replay = replay_report()
    app.render_trace_info(result)
    assert "**REPLAY** of `2026-11-30T10-00-00_unit_live.json`" in texts(st.info)
    assert "(live, `claude-haiku-5-5`)" in texts(st.info) and "no API call was made" in texts(st.info)
    assert "**Exact reproduction** — compatible inputs and identical execution results" in texts(st.success)
    st.error.assert_not_called()
    st.warning.assert_not_called()


def test_render_trace_info_incompatible_inputs_with_identical_results_is_never_green(st, result):
    result.replay = replay_report(compatibility=["documents changed, added or removed since recording: D001"])
    app.render_trace_info(result)
    assert "**Diagnostic replay, not a reproduction**" in texts(st.error)
    assert "- documents changed, added or removed since recording: D001" in texts(st.error)
    assert "does not reproduce the recorded run" in texts(st.warning)
    st.success.assert_not_called()


def test_render_trace_info_compatible_inputs_with_different_results(st, result):
    result.replay = replay_report(differences=["termination: recorded completed, replayed api_error"])
    app.render_trace_info(result)
    assert (
        "Execution results differ from the recorded run:\n- termination: recorded completed, replayed api_error"
        in texts(st.error)
    )
    assert "Diagnostic replay" not in texts(st.error)
    st.success.assert_not_called()
    st.warning.assert_not_called()


def test_render_trace_info_incompatible_inputs_and_different_results(st, result):
    result.replay = replay_report(
        compatibility=["system prompt changed since recording"], differences=["tool calls: recorded 1, replayed 2"]
    )
    app.render_trace_info(result)
    assert st.error.call_count == 2 and "system prompt changed" in texts(st.error)
    assert "tool calls: recorded 1, replayed 2" in texts(st.error)
    st.success.assert_not_called()
    st.warning.assert_not_called()


def test_render_entries_without_proposal(st):
    app.render_entries(SimpleNamespace(run=SimpleNamespace(proposal=None)), None)
    st.warning.assert_called_once_with("No proposal was produced.")


def test_render_entries_with_issues_and_general_findings(st, books, result):
    result.run.proposal.issues = Proposal.model_validate(
        {"issues": [{"kind": "contradiction", "description": "gap", "doc_ids": ["D001"], "entry_ids": []}]}
    ).issues
    result.report.general = [Finding(severity=Severity.WARNING, category="agent", message="unknown doc")]
    result.report.assessments[0].findings = [Finding(severity=Severity.REVIEW, category="evidence", message="m")]
    app.render_entries(result, books.context)
    assert "**contradiction** — gap" in texts(st.warning) and "Entries: —" in texts(st.warning)
    assert "warning: unknown doc" in texts(st.caption)
    assert "- :orange[review] `evidence` m" in texts(st.markdown)
    assert "payment `PO-88213`" in texts(st.caption)


def test_render_entries_without_issues(st, books, result):
    result.run.proposal.entries[0].payment_ref = None
    app.render_entries(result, books.context)
    assert "None." in texts(st.caption) and "payment `—`" in texts(st.caption)
    assert ":green[**validated**]" in texts(st.markdown)


@pytest.mark.parametrize(
    "status, element",
    [("complete", "success"), ("partial", "warning"), ("incomplete", "error"), ("unavailable", "error")],
)
def test_render_statements_banner_matches_ledger_status(st, result, status, element):
    result.ledger_status = status
    app.render_statements(result, "EUR")
    assert f"**PROVISIONAL** ledger status: {status.upper()}" in texts(getattr(st, element))


def test_render_statements_stops_without_statements(st):
    r = SimpleNamespace(
        ledger_status="unavailable", notes=["no proposal"], balance_sheet=None, unreferenced_documents=["D002"]
    )
    app.render_statements(r, "EUR")
    assert "- no proposal" in texts(st.markdown)
    assert "informational" in texts(st.info) and "D002" in texts(st.info)
    st.dataframe.assert_not_called()


def test_render_statements_full(st, result):
    app.render_statements(result, "EUR")
    assert "Balanced ✅" in texts(st.caption) and "Assets = Liabilities + Equity ✅" in texts(st.caption)
    assert "Excluded" not in texts(st.markdown)
    assert "(informational" in texts(st.info) and texts(st.info).endswith("D002")  # payment confirmation uncited
    assert "does not guarantee that the model found every economic event" in texts(st.success)
    assert "**1000 Bank** — opening 5,000.00, closing 4,000.00" in texts(st.markdown)
    assert st.dataframe.call_count == 4 + sum(1 for a in result.general_ledger if a.rows)


def test_render_statements_exclusions_imbalances_and_no_bank(st, result):
    result.excluded = {"E2": "needs_review"}
    result.unreferenced_documents = []
    result.bank_reconciliation = []
    result.trial_balance = TrialBalance(
        rows=[TrialBalanceRow(code="1", name="x", debit=Decimal("1"), credit=Decimal("0"))],
        total_debit=Decimal("1"),
        total_credit=Decimal("0"),
    )
    result.balance_sheet.total_assets += 1
    result.general_ledger = [
        LedgerAccount(code="3000", name="Cap", opening=Decimal("-5"), rows=[], closing=Decimal("-5"))
    ]
    app.render_statements(result, "EUR")
    assert "E2 (:orange[**needs_review**])" in texts(st.markdown)
    captions = texts(st.caption)
    assert (
        "Not available: no bank statement" in captions
        and "NOT balanced ❌" in captions
        and "Does NOT balance ❌" in captions
    )
    assert st.dataframe.call_count == 3  # P&L, TB, BS; no recon, no ledger rows
    st.info.assert_not_called()  # every document referenced: no diagnostic


# ------------------------------------------------------------------------------ main


@pytest.fixture
def main_env(monkeypatch, st, scenario_unit, result):
    monkeypatch.setattr(app.Settings, "from_env", classmethod(lambda cls: Settings(mode="mock")))
    patch_ui(monkeypatch, list_scenarios=lambda: ["unit"])
    patch_ui(monkeypatch, load_scenario=lambda name: scenario_unit)
    calls = []
    patch_ui(monkeypatch, run_scenario=lambda name, settings: calls.append(name) or result)
    replays = []
    patch_ui(monkeypatch, replay_trace=lambda path: replays.append(path) or result)
    patch_ui(monkeypatch, list_traces=lambda directory, scenario: [])
    searched, asked = [], []
    patch_ui(monkeypatch, render_semantic_search=lambda sc: searched.append(sc.name))  # tested separately
    patch_ui(monkeypatch, render_rag=lambda sc, settings: asked.append(sc.name))  # tested separately
    patch_ui(monkeypatch, render_evals=lambda: None)  # tested separately
    st.radio.return_value = "unit"
    return SimpleNamespace(st=st, calls=calls, replays=replays, searched=searched, asked=asked)


def test_main_before_run_shows_inputs_and_hints(main_env):
    main_env.st.button.return_value = False
    app.main()
    main_env.st.set_page_config.assert_called_once()
    assert main_env.calls == [] and main_env.st.session_state == {"results": {}}
    assert "Unit title" in texts(main_env.st.header) and "MOCK MODE" in texts(main_env.st.info)
    main_env.st.success.assert_not_called()  # no statements before a run


def test_main_hint_on_each_result_tab(monkeypatch, main_env):
    main_env.st.button.return_value = False
    made = []
    main_env.st.tabs.side_effect = lambda labels: made.extend(MagicMock() for _ in labels) or made[-7:]
    app.main()
    for tab in made[1:4]:  # agent run, entries, statements
        tab.info.assert_called_once_with("Press **▶ Run agent** in the sidebar.")
    made[4].info.assert_not_called()  # semantic search works without an agent run
    made[5].info.assert_not_called()  # and so does RAG
    assert main_env.searched == ["unit"] and main_env.asked == ["unit"]


def test_main_runs_and_caches_result(main_env, result):
    main_env.st.button.return_value = True
    app.main()
    assert main_env.calls == ["unit"] and main_env.st.session_state["results"]["unit"] is result
    main_env.st.spinner.assert_called_once()
    main_env.st.button.return_value = False
    app.main()  # cached result is shown without re-running
    assert main_env.calls == ["unit"] and main_env.replays == []
    assert "**PROVISIONAL** ledger status: COMPLETE" in texts(main_env.st.success)


def test_main_replays_selected_trace_without_running_agent(monkeypatch, main_env, result):
    trace = Path("t_unit_live.json")
    patch_ui(monkeypatch, list_traces=lambda directory, scenario: [trace])
    main_env.st.selectbox.return_value = trace
    main_env.st.button.side_effect = [False, True]  # run not clicked, replay clicked
    result.replay = replay_report()
    app.main()
    assert main_env.replays == [trace] and main_env.calls == []
    assert main_env.st.session_state["results"]["unit"] is result
    assert "**REPLAY**" in texts(main_env.st.info)


def test_script_entry_point_calls_main(monkeypatch, scenario_unit, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_TRACE_DIR", str(tmp_path))
    fake = fake_streamlit()
    fake.radio.side_effect = lambda label, options, **kw: "unit" if label == "Scenario" else options[0]
    fake.button.return_value = False
    monkeypatch.setitem(sys.modules, "streamlit", fake)  # for the script itself
    # the view modules are already imported: their Streamlit and their cached services are replaced, as the fake
    # ``st.cache_resource`` would have done
    patch_ui(monkeypatch, st=fake, get_qdrant=MagicMock(), get_embedder=MagicMock(), get_reranker=MagicMock())
    monkeypatch.setattr(ingestion, "list_scenarios", lambda: ["unit"])
    monkeypatch.setattr(ingestion, "load_scenario", lambda name: scenario_unit)
    runpy.run_path(str(APP_PATH), run_name="__main__")
    fake.set_page_config.assert_called_once()
    assert "Unit title" in texts(fake.header)


# ------------------------------------------------------------------ accounting live consent (one run per confirmation)


def test_mock_runs_need_no_consent(st, scenario_unit, no_traces):
    st.radio.return_value, st.button.return_value = "unit", True
    assert app.render_sidebar(Settings(mode="mock"), ["unit"], {"unit": scenario_unit})[1] is True
    st.checkbox.assert_not_called()


@pytest.mark.parametrize("confirmed", [True, False])
def test_a_live_run_needs_its_own_confirmation(st, scenario_unit, no_traces, confirmed):
    st.radio.return_value, st.button.return_value, st.checkbox.return_value = "unit", True, confirmed
    st.session_state[common_ui.CONSENT_NONCE] = 3
    assert app.render_sidebar(Settings(mode="live"), ["unit"], {"unit": scenario_unit})[1] is confirmed
    label, kwargs = st.checkbox.call_args.args[0], st.checkbox.call_args.kwargs
    assert label.startswith("I authorize one live run") and kwargs == {"value": False, "key": "accounting_live_unit_3"}
    assert st.button.call_args_list[0].kwargs["disabled"] is not confirmed


def test_a_live_run_uses_up_the_confirmation(monkeypatch, main_env, result):
    monkeypatch.setattr(app.Settings, "from_env", classmethod(lambda cls: Settings(mode="live")))
    main_env.st.button.return_value = main_env.st.checkbox.return_value = True
    app.main()
    assert main_env.calls == ["unit"] and main_env.st.session_state[common_ui.CONSENT_NONCE] == 1
    main_env.st.checkbox.return_value = False  # the next render shows a fresh, unchecked confirmation
    app.main()
    assert main_env.calls == ["unit"] and main_env.st.checkbox.call_args.kwargs["key"] == "accounting_live_unit_1"
    assert "LIVE MODE" in texts(main_env.st.error)
