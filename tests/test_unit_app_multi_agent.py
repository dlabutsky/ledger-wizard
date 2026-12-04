"""Unit tests for the opt-in multi-agent demonstration in the "Ask documents (RAG)" tab (streamlit, Qdrant, models
and the workflow mocked; results come from real workflow runs over stubbed retrieval)."""

from types import SimpleNamespace

import pytest
from test_unit_agentic import INV, QUESTION, Model, answer, index, search  # noqa: F401
from test_unit_app_rag import SCENARIO as APP_SCENARIO
from test_unit_app_rag import ui  # noqa: F401
from test_unit_multi_agent import CITE_INV, rv
from test_unit_multi_agent import run as run_workflow
from test_unit_rag import message
from ui_support import patch_ui, texts

import app
from ledger_wizard.config import Settings
from ledger_wizard.rag.multi_agent_demos import DEMOS
from ledger_wizard.ui import common as common_ui
from ledger_wizard.ui import multi_agent as multi_agent_ui
from ledger_wizard.ui import rag as rag_ui

pytestmark = pytest.mark.unit
MULTI = list(rag_ui.PIPELINE_LABELS)[3]
DEMO_SCENARIO = SimpleNamespace(name="a_normal", title="A", description="", documents=[])


@pytest.fixture
def ma(ui, index, monkeypatch):  # noqa: F811
    index.results = {"NW-118": [INV]}
    env = SimpleNamespace(choice=multi_agent_ui.OWN_QUESTION, calls=[], result=None)
    ui.st.radio.side_effect = lambda label, options, **kw: (
        env.choice if label == "Demonstration" else MULTI if label == "Pipeline" else options[0]
    )

    def fake_ask(retrieval, scenario, question, **kw):
        env.calls.append(
            (
                retrieval.embedder,
                scenario.name,
                question,
                kw | {"reranker": retrieval.reranker, "top_k": retrieval.settings.top_k},
            )
        )
        return env.result

    patch_ui(monkeypatch, ask_multi_agent=fake_ask)
    return SimpleNamespace(ui=ui, st=ui.st, env=env, index=index)


def accepted():
    return run_workflow(Model(message(search("NW-118")), message(answer(cites=CITE_INV)), rv("accept")))


def held():
    bad = [(INV.hit.chunk_id, "EUR 900.00")]
    return run_workflow(
        Model(
            message(search("NW-118")),
            message(answer(cites=bad)),
            rv("accept"),
            message(answer(cites=bad)),
            rv("accept"),
        )
    )


def test_the_default_pipeline_is_unchanged_and_multi_agent_is_opt_in():
    assert list(rag_ui.PIPELINE_LABELS.values()) == ["standard", "agentic", "langgraph", "multi_agent"]


def test_the_tab_routes_to_the_demonstration_and_runs_offline_stand_ins(ma):
    ma.ui.clicks, ma.env.result = True, accepted()
    app.render_rag(APP_SCENARIO, Settings())
    ((embedder, scenario, question, kw),) = ma.env.calls
    assert (embedder, scenario, question) == ("EMBEDDER", "unit", "What is due?")
    assert kw["generation"] == "mock" and "model_client" not in kw and kw["reranker"] == "RERANKER"
    assert "no API call" in texts(ma.st.info) and "not model intelligence" in texts(ma.st.info)
    assert "PUBLISHED" in texts(ma.st.success) and multi_agent_ui.PUBLISH_NOTE in texts(ma.st.success)
    assert ma.st.graphviz_chart.called and ma.st.json.called and ma.ui.asked == []  # no other pipeline ran
    rows = [c.args[0] for c in ma.st.dataframe.call_args_list]
    assert any(r and r[0].get("Role") == "researcher" for r in rows)
    assert any(r and r[0].get("Decision") == "accept" for r in rows)


def test_a_scripted_demonstration_uses_its_script_and_limits(ma):
    demo = next(d for d in DEMOS if d.key == "budget")
    ma.env.choice, ma.ui.clicks, ma.env.result = f"Scripted: {demo.title}", True, held()
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    ((_, scenario, question, kw),) = ma.env.calls
    assert (scenario, question, kw["top_k"], kw["limits"]) == ("a_normal", demo.question, 1, demo.limits)
    assert kw["model_client"].model == "scripted-demo"
    assert "expected end: `budget_exhausted`" in texts(ma.st.markdown)
    assert "NOT PUBLISHED" in texts(ma.st.error) and "Citation check:" in texts(ma.st.error)
    assert not ma.st.success.called  # a held candidate is never rendered as an answer


def test_nothing_runs_without_a_question_model_or_loadable_models(ma, monkeypatch):
    ma.ui.question, ma.ui.clicks = "  ", True
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    assert "Enter a question." in texts(ma.st.warning) and ma.env.calls == []
    ma.ui.question, ma.ui.model_cached, ma.ui.clicks = "What is due?", False, False  # the button is disabled
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    assert "not in the local cache" in texts(ma.st.info)
    assert ma.st.button.call_args.kwargs["disabled"] is True
    ma.ui.model_cached, ma.ui.load_error, ma.ui.clicks = True, RuntimeError("no model"), True
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    assert "Could not load a model: RuntimeError: no model" in texts(ma.st.error) and ma.env.calls == []


def test_a_stored_result_is_shown_only_for_the_same_question_and_choice(ma):
    ma.st.session_state[multi_agent_ui.MULTI_AGENT_KEY] = {
        "scenario": "a_normal",
        "choice": multi_agent_ui.OWN_QUESTION,
        "question": "other",
        "result": accepted(),
    }
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    assert not ma.st.graphviz_chart.called
    ma.st.session_state[multi_agent_ui.MULTI_AGENT_KEY]["question"] = "What is due?"
    multi_agent_ui.render_multi_agent(DEMO_SCENARIO, Settings(), "client", common_ui.ChunkingConfig())
    assert ma.st.graphviz_chart.called


def test_a_result_without_reviews_shows_no_review_table(ma, monkeypatch):
    from ledger_wizard.rag import multi_agent

    assert multi_agent_ui.multi_agent_review_rows(held())[0]["Decision"] == "accept"
    row = multi_agent_ui.multi_agent_usage_rows(accepted())[1]
    assert row.pop("Generation latency (ms)") >= 0
    assert row == {
        "Role": "reviewer",
        "Model calls": 1,
        "Searches": "",
        "Input tokens": 1200,
        "Output tokens": 80,
        "Est. cost (USD)": Settings().estimate_cost(1200, 80),
    }
    monkeypatch.setattr(multi_agent, "preflight_error", lambda *a: "retrieval preflight failed: stale")
    multi_agent_ui._render_multi_agent_result(run_workflow(Model()))
    assert "NOT PUBLISHED" in texts(ma.st.error) and "Reviewer decisions" not in texts(ma.st.markdown)
    assert QUESTION  # the stubbed retrieval answers the shared test question
