"""Test support for the Streamlit presentation layer (``app.py`` and ``ledger_wizard.ui``): a fake ``st`` and one
patch helper. Unit tests replace Streamlit and the app's services at this boundary."""

from unittest.mock import MagicMock

import app
from ledger_wizard.ui import accounting, answers, common, conversation, evaluation, multi_agent, rag, search

UI_MODULES = (app, common, accounting, search, answers, conversation, multi_agent, rag, evaluation)


def fake_streamlit() -> MagicMock:
    fake = MagicMock(name="st")
    fake.columns.side_effect = lambda spec: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
    fake.tabs.side_effect = lambda labels: [MagicMock(name=f"tab{i}") for i, _ in enumerate(labels)]
    fake.session_state = {}
    return fake


def texts(mock_method) -> str:
    return " ".join(str(c.args[0]) for c in mock_method.call_args_list if c.args)


def patch_ui(monkeypatch, **names) -> None:
    """Replace each name in every UI module that uses it (the modules import Streamlit and their services by name)."""
    for name, value in names.items():
        found = [m for m in UI_MODULES if hasattr(m, name)]
        assert found, f"no UI module uses {name!r}"
        for module in found:
            monkeypatch.setattr(module, name, value)
