"""Headless smoke test of the Streamlit UI in mock mode (no browser, no API)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.mark.parametrize(
    "index, banner",
    [(0, "COMPLETE"), (1, "COMPLETE"), (2, "PARTIAL"), (3, "COMPLETE")],  # 3 = first FinBalance import
)
def test_scenario_runs_in_ui(monkeypatch, index, banner):
    monkeypatch.setenv("LEDGERWIZARD_MODE", "mock")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "MOCK MODE" in at.info[0].value
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[index]).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    texts = " ".join(el.value for el in [*at.success, *at.warning, *at.error])
    assert banner in texts

pytestmark = pytest.mark.ui
