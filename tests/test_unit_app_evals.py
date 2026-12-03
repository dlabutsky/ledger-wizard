"""Unit tests: the read-only "Evaluation & observability" view (Streamlit mocked; synthetic reports and spans)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_unit_app import fake_streamlit, texts
from test_unit_evals import ann, aset, entry, saved_report

import app

pytestmark = pytest.mark.unit
REFS = {"q1": {"acceptable_statuses": ["answered"], "expected_answer": "x", "expected_sources": ["D1"]}}


def span(name, span_id, parent=None, start=0, end=1_000_000, trace="t" * 32, **attributes):
    return {"name": name, "trace_id": trace, "span_id": span_id, "parent_id": parent, "kind": "internal",
            "start_ns": start, "end_ns": end, "duration_ms": (end - start) / 1e6, "status": "unset",
            "attributes": attributes, "events": [], "links": []}


@pytest.fixture
def view(monkeypatch, tmp_path):
    st = fake_streamlit()
    st.multiselect.side_effect = lambda label, options, default, **kw: list(default)
    st.selectbox.side_effect = lambda label, options, **kw: options[0]
    monkeypatch.setattr(app, "st", st)
    monkeypatch.setenv("LEDGERWIZARD_EVAL_DIR", str(tmp_path / "rag_eval"))
    monkeypatch.setenv("LEDGERWIZARD_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    monkeypatch.setattr(app, "load_references", lambda: REFS)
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
    bad = entry("q1", answer={"status": "answered", "answer": "EUR 9"}, citations=[], citation_state="failed",
                citation_problems=["must cite"])
    write_report(view, "2026-12-01_live_rag_eval.json", saved_report(bad))
    write_report(view, "2026-12-02_mock_rag_eval.json", saved_report(entry()))
    notes = view.root / "rag_eval" / "annotations"
    notes.mkdir()
    for i, kind in enumerate(("human", "assistant_review", "llm_judge")):
        (notes / f"{i}.json").write_text(aset(kind, ann("q1"), report="2026-12-01_live_rag_eval.json")
                                         .model_dump_json(), encoding="utf-8")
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
    assert "No other reviews for these runs." in captions and "no live judge has been run" in captions
    assert "No deterministic failure signals in this run" in captions


def test_no_report_chosen_shows_no_tables(view):
    write_report(view, "r_mock_rag_eval.json", saved_report(entry()))  # not live: not preselected
    app.render_evals()
    assert all("Status match" not in (c.args[0][0] if c.args[0] else {}) for c in view.st.dataframe.call_args_list)


def test_span_timeline_and_review_phases(view):
    folder = view.root / "telemetry"
    folder.mkdir()
    records = [span("invoke_agent agentic_rag", "a" * 16, ledgerwizard__x=1),
               span("retrieval", "b" * 16, parent="a" * 16, start=10, end=20,
                    **{"ledgerwizard.retrieval.hits": 5, "ledgerwizard.retrieval.transport": "local"}),
               span("human_review decision", "c" * 16, trace="u" * 32,
                    **{"ledgerwizard.review.decision": "approve", "ledgerwizard.review.waiting_ms": 40.0,
                       "ledgerwizard.original.total_ms": 9.0, "gen_ai.conversation.id": "f" * 32})]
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
    assert app.fraction(None) == "–" and app.fraction({"n": 0, "of": 0, "rate": None}) == "–"
    assert app.fraction({"n": 3, "of": 4, "rate": 0.75}) == "3/4 (75%)"
    assert app.category_rows({"by_category": {"c": {"questions": 1, "status_match": None,
                                                    "required_sources_in_context": None,
                                                    "answers_citations_verified": None}}})[0]["Status match"] == "–"


def test_replay_banner_reports_final_result_and_provenance(monkeypatch):
    st = fake_streamlit()
    monkeypatch.setattr(app, "st", st)
    rep = SimpleNamespace(trace="t.json", recorded_at="x", recorded_mode="live", recorded_model="m", compatibility=[],
                          differences=[], final_result="different", final_result_differences=["balances.1000: a"],
                          provenance={"status": "partially_verifiable"})
    app.render_trace_info(SimpleNamespace(trace_path="", replay=rep))
    assert "differs from the recorded snapshot" in texts(st.error) and "Provenance: partially verifiable" in texts(
        st.caption)
    st2 = fake_streamlit()
    monkeypatch.setattr(app, "st", st2)
    app.render_trace_info(SimpleNamespace(trace_path="", replay=SimpleNamespace(**(vars(rep) | {
        "final_result": "unavailable", "provenance": None}))))
    assert "recorded before final-result snapshots existed" in texts(st2.caption)
    st2.error.assert_not_called()
    assert isinstance(MagicMock(), MagicMock)


def test_spans_without_a_review_show_no_review_table(view):
    folder = view.root / "telemetry"
    folder.mkdir()
    (folder / "s.jsonl").write_text(json.dumps(span("invoke_workflow standard_rag", "a" * 16)), encoding="utf-8")
    app.render_evals()
    assert not any(c.args[0] and "Human waiting ms" in c.args[0][0] for c in view.st.dataframe.call_args_list)
