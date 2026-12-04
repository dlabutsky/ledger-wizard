"""Unit tests: the read-only "Evaluation & observability" view (Streamlit mocked; synthetic reports and spans)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from eval_support import ann, aset, dataset_file, entry, saved_report
from ui_support import fake_streamlit, patch_ui, texts

import app
from ledger_wizard import telemetry
from ledger_wizard.rag.evals import annotations
from ledger_wizard.ui import evaluation as evaluation_ui

pytestmark = pytest.mark.unit
REFS = {"q1": {"acceptable_statuses": ["answered"], "expected_answer": "x", "expected_sources": ["D1"]}}


def span(name, span_id, parent=None, start=0, end=1_000_000, trace="t" * 32, **attributes):
    return {
        "name": name,
        "trace_id": trace,
        "span_id": span_id,
        "parent_id": parent,
        "kind": "internal",
        "start_ns": start,
        "end_ns": end,
        "duration_ms": (end - start) / 1e6,
        "status": "unset",
        "attributes": attributes,
        "events": [],
        "links": [],
    }


@pytest.fixture
def view(monkeypatch, tmp_path):
    st = fake_streamlit()
    st.multiselect.side_effect = lambda label, options, default, **kw: list(default)
    st.selectbox.side_effect = lambda label, options, **kw: options[0]
    patch_ui(monkeypatch, st=st)
    monkeypatch.setenv("LEDGERWIZARD_EVAL_DIR", str(tmp_path / "rag_eval"))
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    data = tmp_path / "questions.json"
    data.write_text(
        json.dumps(
            {"questions": [{"id": "q1", "scenario": "s", "category": "cat", "question": "What is due?"} | REFS["q1"]]}
        ),
        encoding="utf-8",
    )
    patch_ui(monkeypatch, DATASET=data)
    patch_ui(monkeypatch, GitHistory=lambda: None)
    return SimpleNamespace(st=st, root=tmp_path)


def write_report(view, name, report):
    folder = view.root / "rag_eval"
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(report), encoding="utf-8")


def test_nothing_saved_yet_is_explained(view):
    app.render_evals()
    info = texts(view.st.info)
    assert "No saved evaluation reports" in info and "No saved spans" in info
    view.st.dataframe.assert_not_called()


def test_reports_annotations_and_failed_cases_are_shown_with_denominators(view):
    bad = entry(
        "q1",
        answer={"status": "answered", "answer": "EUR 9"},
        citations=[],
        citation_state="failed",
        citation_problems=["must cite"],
    )
    write_report(view, "2026-12-01_live_rag_eval.json", saved_report(bad))
    write_report(view, "2026-12-02_mock_rag_eval.json", saved_report(entry()))
    notes = view.root / "rag_eval" / "annotations"
    notes.mkdir()
    for i, kind in enumerate(("human", "assistant_review", "llm_judge")):
        (notes / f"{i}.json").write_text(
            aset(kind, ann("q1"), report="2026-12-01_live_rag_eval.json").model_dump_json(), encoding="utf-8"
        )
    app.render_evals()
    tables = [c.args[0] for c in view.st.dataframe.call_args_list]
    (row,) = next(t for t in tables if t and "Status match" in t[0] and "Model calls" in t[0])
    assert row["Status match"] == "1/1 (100%)" and row["Answers with verified citations"] == "0/1 (0%)"
    assert row["Est. cost (recorded)"] == "$0.000150" and row["Model calls"] == 1
    human = next(t for t in tables if t and t[0].get("Type") == "human")
    assert human[0]["Correct"] == "1/1 (100%)" and human[0]["Ungraded runs"] == 0
    assert any(t and t[0].get("Type") == "llm_judge" for t in tables)
    assert any(t and t[0].get("Reasons") == "citation failure" for t in tables)
    provenance = next(t for t in tables if t and "Manifest" in t[0])
    assert provenance[0]["Rerank"] == "True" and provenance[0]["Manifest"].startswith("absent")
    assert "no difference is claimed to be statistically significant" in texts(view.st.caption)


def test_missing_human_and_judge_grades_are_stated_not_hidden(view):
    write_report(view, "r_live_rag_eval.json", saved_report(entry()))
    app.render_evals()
    captions = texts(view.st.caption)
    assert "No human annotations exist for these runs; human grading is still needed." in captions
    assert "No other reviews for these runs." in captions and "No judge verdicts for these runs." in captions
    assert "No deterministic failure signals in this run" in captions


def test_no_report_chosen_shows_no_tables(view):
    write_report(view, "r_mock_rag_eval.json", saved_report(entry()))  # not live: not preselected
    app.render_evals()
    assert all("Status match" not in (c.args[0][0] if c.args[0] else {}) for c in view.st.dataframe.call_args_list)


def test_span_timeline_and_review_phases(view):
    folder = view.root / "telemetry"
    folder.mkdir()
    records = [
        span("invoke_agent agentic_rag", "a" * 16, ledgerwizard__x=1),
        span(
            "retrieval",
            "b" * 16,
            parent="a" * 16,
            start=10,
            end=20,
            **{"ledgerwizard.retrieval.hits": 5, "ledgerwizard.retrieval.transport": "local"},
        ),
        span(
            "human_review decision",
            "c" * 16,
            trace="u" * 32,
            **{
                "ledgerwizard.review.decision": "approve",
                "ledgerwizard.review.waiting_ms": 40.0,
                "ledgerwizard.original.total_ms": 9.0,
                "gen_ai.conversation.id": "f" * 32,
            },
        ),
    ]
    (folder / "demo.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    app.render_evals()
    tables = [c.args[0] for c in view.st.dataframe.call_args_list]
    timeline = next(t for t in tables if t and "Span" in t[0])
    assert [r["Span"] for r in timeline] == ["invoke_agent agentic_rag", "  retrieval"]
    assert timeline[1]["Details"] == "transport=local, hits=5"
    phases = next(t for t in tables if t and "Human waiting ms" in t[0])
    assert phases[0]["Human waiting ms"] == 40.0 and phases[0]["Decision"] == "approve"
    fmt = view.st.selectbox.call_args_list[-1].kwargs["format_func"]
    assert fmt({"name": "n", "spans": 2, "duration_ms": 1.0}) == "n · 2 spans · 1.0 ms"


def test_an_empty_spans_file_holds_no_trace(view):
    folder = view.root / "telemetry"
    folder.mkdir()
    (folder / "empty.jsonl").write_text("", encoding="utf-8")
    app.render_evals()
    assert "This file holds no complete trace." in texts(view.st.caption)
    assert view.st.selectbox.call_args_list[0].kwargs["format_func"](folder / "empty.jsonl") == "empty.jsonl"


def test_fraction_never_shows_a_bare_percentage():
    assert evaluation_ui.fraction(None) == "–" and evaluation_ui.fraction({"n": 0, "of": 0, "rate": None}) == "–"
    assert evaluation_ui.fraction({"n": 3, "of": 4, "rate": 0.75}) == "3/4 (75%)"
    assert (
        evaluation_ui.category_rows(
            {
                "by_category": {
                    "c": {
                        "questions": 1,
                        "status_match": None,
                        "required_sources_in_context": None,
                        "answers_citations_verified": None,
                    }
                }
            }
        )[0]["Status match"]
        == "–"
    )


def test_replay_banner_reports_final_result_and_provenance(monkeypatch):
    st = fake_streamlit()
    patch_ui(monkeypatch, st=st)
    rep = SimpleNamespace(
        trace="t.json",
        recorded_at="x",
        recorded_mode="live",
        recorded_model="m",
        compatibility=[],
        differences=[],
        final_result="different",
        final_result_differences=["balances.1000: a"],
        provenance={"status": "partially_verifiable"},
    )
    app.render_trace_info(SimpleNamespace(trace_path="", replay=rep))
    assert "differs from the recorded snapshot" in texts(st.error) and "Provenance: partially verifiable" in texts(
        st.caption
    )
    st2 = fake_streamlit()
    patch_ui(monkeypatch, st=st2)
    app.render_trace_info(
        SimpleNamespace(
            trace_path="", replay=SimpleNamespace(**(vars(rep) | {"final_result": "unavailable", "provenance": None}))
        )
    )
    assert "recorded before final-result snapshots existed" in texts(st2.caption)
    st2.error.assert_not_called()
    assert isinstance(MagicMock(), MagicMock)


def test_spans_without_a_review_show_no_review_table(view):
    folder = view.root / "telemetry"
    folder.mkdir()
    (folder / "s.jsonl").write_text(json.dumps(span("invoke_workflow standard_rag", "a" * 16)), encoding="utf-8")
    app.render_evals()
    assert not any(c.args[0] and "Human waiting ms" in c.args[0][0] for c in view.st.dataframe.call_args_list)


def test_reference_mismatches_rejected_annotations_and_workflow_decisions_are_shown(view):
    """13.1: changed references are refused unless regrading; contradicting annotation sets are not used; questions
    whose identity changed are listed; human approvals appear as workflow decisions, not grades."""
    view.st.checkbox.return_value = False  # no regrading requested
    changed = saved_report(entry()) | {"dataset_sha256": "0" * 64}  # graded with another reference version
    write_report(view, "2026-12-01_changed_live_rag_eval.json", changed)
    unknown = saved_report(entry(), entry("q-gone"))
    write_report(view, "2026-12-02_ok_live_rag_eval.json", unknown)
    notes = view.root / "rag_eval" / "annotations"
    notes.mkdir()
    (notes / "stale.json").write_text(
        aset("llm_judge", ann("q1"), report="2026-12-02_ok_live_rag_eval.json")
        .model_copy(update={"report_sha256": "f" * 64})
        .model_dump_json(),
        encoding="utf-8",
    )
    decisions = view.root / "rag_eval" / "decisions"
    decisions.mkdir()
    (decisions / "d.json").write_text(
        json.dumps(
            {
                "report": "cp12.json",
                "question_id": "turn-3",
                "decision": "approve",
                "submitted_by": "project owner",
                "basis": "assistant review forwarded by the user",
                "reason": "supported",
            }
        ),
        encoding="utf-8",
    )
    app.render_evals()
    warnings = texts(view.st.warning)
    assert (
        "changed since this report was graded" in warnings and "were not used: report fingerprint differs" in warnings
    )
    assert "q-gone not graded (unknown question id in the reference version)" in texts(view.st.caption)
    tables = [c.args[0] for c in view.st.dataframe.call_args_list]
    (decision,) = next(t for t in tables if t and "Submitted by" in t[0])
    assert decision["Decision"] == "approve" and decision["Basis"].startswith("assistant review")
    (row,) = next(t for t in tables if t and "References" in t[0])
    assert row["References"] == "unverifiable"
    view.st.checkbox.return_value = True  # explicit regrading: graded and labelled
    view.st.dataframe.reset_mock()
    app.render_evals()
    rows = next(c.args[0] for c in view.st.dataframe.call_args_list if c.args[0] and "References" in c.args[0][0])
    assert [r["References"] for r in rows] == ["regraded", "unverifiable"]


@pytest.fixture
def all_files_view(monkeypatch, tmp_path):
    st = fake_streamlit()
    st.multiselect.side_effect = lambda label, options, default, **kw: list(options)
    st.selectbox.side_effect = lambda label, options, **kw: options[0]
    st.checkbox.return_value = False
    patch_ui(monkeypatch, st=st)
    monkeypatch.setenv("LEDGERWIZARD_EVAL_DIR", str(tmp_path / "rag_eval"))
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    patch_ui(monkeypatch, DATASET=dataset_file(tmp_path))
    patch_ui(monkeypatch, GitHistory=lambda: None)
    return SimpleNamespace(st=st, root=tmp_path)


def test_malformed_files_are_named_and_skipped(all_files_view):
    base = all_files_view.root / "rag_eval"
    (base / "annotations").mkdir(parents=True)
    (base / "decisions").mkdir()
    (base / "a_live_rag_eval.json").write_text(json.dumps(saved_report(entry())), encoding="utf-8")
    (base / "b_live_rag_eval.json").write_text('{"questions": [', encoding="utf-8")  # truncated
    (base / "c_live_rag_eval.json").write_text('{"questions": []}', encoding="utf-8")  # no config / settings
    (base / "annotations" / "bad.json").write_text("{", encoding="utf-8")
    (base / "annotations" / "ok.json").write_text(
        aset("assistant_review", ann("q1"), report="a_live_rag_eval.json").model_dump_json(), encoding="utf-8"
    )
    (base / "decisions" / "bad.json").write_text('{"decision": "maybe"}', encoding="utf-8")
    spans = all_files_view.root / "telemetry"
    spans.mkdir()
    good = {
        "name": "invoke_workflow standard_rag",
        "trace_id": "t" * 32,
        "span_id": "a" * 16,
        "parent_id": None,
        "kind": "internal",
        "start_ns": 0,
        "end_ns": 1_000_000,
        "duration_ms": 1.0,
        "status": "unset",
        "attributes": {"ledgerwizard.recorded_usage.input_tokens": 5},
        "events": [],
        "links": [],
    }
    (spans / "s.jsonl").write_text(json.dumps(good) + '\n{"name": "cut', encoding="utf-8")
    app.render_evals()
    warnings = texts(all_files_view.st.warning)
    assert "Could not read b_live_rag_eval.json: JSONDecodeError" in warnings
    assert "Could not read c_live_rag_eval.json: KeyError" in warnings and "Could not read bad.json" in warnings
    assert "Could not read decision file bad.json: ValidationError" in warnings
    assert "Skipped a malformed span record: s.jsonl line 2" in warnings
    tables = [c.args[0] for c in all_files_view.st.dataframe.call_args_list]
    assert any(t and t[0].get("Run") == "a_live" for t in tables)  # the valid report still renders
    timeline = next(t for t in tables if t and "Span" in t[0])
    assert timeline[0]["Details"] == "recorded_input_tokens=5"  # recorded usage is labelled apart
    with pytest.raises(json.JSONDecodeError):
        annotations.load_annotation_dir(base / "annotations")  # without an error list it still raises
    with pytest.raises(json.JSONDecodeError):
        telemetry.load_spans(spans / "s.jsonl")
