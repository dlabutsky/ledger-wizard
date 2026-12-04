"""Load a scenario folder into normalized domain objects.

Layouts:
  native:     <scenario>/context.toml  and  <scenario>/documents/D001_<doc_type>.txt
  FinBalance: <scenario>/finbalance_input.json  (see ledger_wizard.finbalance)
Only plain text is supported for now; other formats (PDF, OCR) should become
additional readers that return the same SourceDocument.
"""

from __future__ import annotations

import tomllib
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from ledger_wizard.domain import AccountingContext, SourceDocument

SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "data" / "scenarios"
FINBALANCE_INPUT = "finbalance_input.json"


class Scenario(BaseModel):
    name: str
    title: str
    description: str
    context: AccountingContext
    documents: list[SourceDocument]


def load_context(path: Path) -> tuple[AccountingContext, dict]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = raw.pop("scenario", {})
    raw["opening_balances"] = {k: Decimal(v) for k, v in raw.get("opening_balances", {}).items()}
    context = AccountingContext.model_validate(raw)
    check_opening_balances(context)
    return context, meta


def check_opening_balances(context: AccountingContext) -> None:
    total = sum(context.opening_balances.values(), Decimal(0))
    if total != 0:
        raise ValueError(f"opening balances do not balance (net {total})")
    unknown = set(context.opening_balances) - {a.code for a in context.accounts}
    if unknown:
        raise ValueError(f"opening balances for unknown accounts: {sorted(unknown)}")


def load_documents(folder: Path) -> list[SourceDocument]:
    docs = []
    for path in sorted(folder.glob("*.txt")):
        doc_id, _, doc_type = path.stem.partition("_")
        text = path.read_text(encoding="utf-8")
        title = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        docs.append(
            SourceDocument(doc_id=doc_id, filename=path.name, doc_type=doc_type or None, title=title, text=text)
        )
    return docs


def load_scenario(name_or_path: str | Path) -> Scenario:
    path = Path(name_or_path)
    if not path.is_dir():
        path = SCENARIOS_DIR / str(name_or_path)
    if (path / FINBALANCE_INPUT).exists():
        from ledger_wizard.finbalance import load_finbalance_scenario  # adapter depends on this module

        return load_finbalance_scenario(path)
    context, meta = load_context(path / "context.toml")
    return Scenario(
        name=path.name,
        title=meta.get("title", path.name),
        description=meta.get("description", ""),
        context=context,
        documents=load_documents(path / "documents"),
    )


def document_types(scenario: Scenario) -> list[str]:
    """The scenario's document types, sorted and without empty ones: the filter values offered to models and users."""
    return sorted({d.doc_type for d in scenario.documents if d.doc_type})


def list_scenarios() -> list[str]:
    return sorted(
        p.name for p in SCENARIOS_DIR.iterdir() if (p / "context.toml").exists() or (p / FINBALANCE_INPUT).exists()
    )
