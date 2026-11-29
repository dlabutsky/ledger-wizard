"""Headless smoke test of the Streamlit UI in mock mode (no browser, no API, no Qdrant server).

The Semantic Search tab gets a Qdrant local-mode client instead of a server connection.
"""

from pathlib import Path

import pytest
import streamlit as st
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

from ledger_wizard.retrieval import cli

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline_qdrant(monkeypatch):
    monkeypatch.setenv("LEDGERWIZARD_MODE", "mock")
    monkeypatch.setattr(cli, "connect", lambda: QdrantClient(":memory:"))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.mark.parametrize(
    "index, banner",
    [(0, "COMPLETE"), (1, "COMPLETE"), (2, "PARTIAL"), (3, "COMPLETE")],  # 3 = first FinBalance import
)
def test_scenario_runs_in_ui(index, banner):
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "MOCK MODE" in at.info[0].value
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[index]).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    texts = " ".join(el.value for el in [*at.success, *at.warning, *at.error])
    assert banner in texts


def test_semantic_search_tab_renders_without_server_or_model():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert [t.label for t in at.tabs][-1] == "🔎 Semantic search"
    assert any("is not indexed yet" in w.value for w in at.warning)
    assert any("**Dimensions** 384" in m.value for m in at.markdown)
    assert "Example query" in [s.label for s in at.selectbox]


pytestmark = pytest.mark.ui
