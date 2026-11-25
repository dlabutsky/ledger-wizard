import json
from pathlib import Path

import pytest

from ledger_wizard.domain import Proposal
from ledger_wizard.ingestion import load_scenario

EXPECTED_DIR = Path(__file__).parent / "expected"
SCENARIOS = ["a_normal", "b_duplicate", "c_inconsistent"]


def load_expected(name: str) -> tuple[Proposal, dict]:
    raw = json.loads((EXPECTED_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return Proposal.model_validate(raw["proposal"]), raw["expected"]


@pytest.fixture
def scenario_b():
    return load_scenario("b_duplicate")
