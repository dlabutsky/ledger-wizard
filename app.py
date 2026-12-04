"""LedgerWizard Streamlit demo: the entry point (``uv run streamlit run app.py``). Presentation only; the views live in ``ledger_wizard.ui``, accounting runs through ``ledger_wizard.workflow`` and question answering through ``ledger_wizard.rag``."""

from __future__ import annotations

import streamlit as st

from ledger_wizard.config import Settings
from ledger_wizard.ingestion import list_scenarios, load_scenario
from ledger_wizard.ui.accounting import (
    render_entries,
    render_inputs,
    render_mode_banner,
    render_run,
    render_sidebar,
    render_statements,
    render_trace_info,
)
from ledger_wizard.ui.common import spend_consent
from ledger_wizard.ui.evaluation import render_evals
from ledger_wizard.ui.rag import render_rag
from ledger_wizard.ui.search import render_semantic_search
from ledger_wizard.workflow import RunResult, replay_trace, run_scenario


def main() -> None:
    st.set_page_config(page_title="LedgerWizard", page_icon="📒", layout="wide")
    settings = Settings.from_env()
    names = list_scenarios()
    scenarios = {n: load_scenario(n) for n in names}
    name, run_clicked, replay_path = render_sidebar(settings, names, scenarios)
    render_mode_banner(settings)

    scenario = scenarios[name]
    results: dict[str, RunResult] = st.session_state.setdefault("results", {})
    if run_clicked:
        if settings.mode == "live":
            spend_consent()  # the confirmation is used up by this run, whatever its outcome
        with st.spinner("Running agent…"):
            results[name] = run_scenario(name, settings)
    elif replay_path is not None:
        results[name] = replay_trace(replay_path)
    result = results.get(name)

    st.header(scenario.title)
    st.caption(scenario.description)
    tab_in, tab_run, tab_entries, tab_fs, tab_search, tab_rag, tab_evals = st.tabs(
        [
            "📄 Inputs",
            "🤖 Agent run",
            "🧾 Entries & validation",
            "📊 Provisional statements",
            "🔎 Semantic search",
            "💬 Ask documents (RAG)",
            "📈 Evaluation & observability",
        ]
    )
    with tab_in:
        render_inputs(scenario)
    with tab_search:
        render_semantic_search(scenario)
    with tab_rag:
        render_rag(scenario, settings)
    with tab_evals:
        render_evals()
    if result is None:
        for tab in (tab_run, tab_entries, tab_fs):
            tab.info("Press **▶ Run agent** in the sidebar.")
        return
    with tab_run:
        render_trace_info(result)
        render_run(result.run)
    with tab_entries:
        render_entries(result, scenario.context)
    with tab_fs:
        render_statements(result, scenario.context.currency)


if __name__ == "__main__":
    main()
