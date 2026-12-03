"""The RAG question set (``evaluation/rag_questions.json``).

``load_questions`` returns only what generation may see (id, scenario, category, question). ``load_references``
returns the reference fields and is called only after all generations of a run have finished (for grading,
annotation and judging); the answering pipeline never receives them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
DATASET = REPO / "evaluation" / "rag_questions.json"
REFERENCE_FIELDS = ("acceptable_statuses", "expected_answer", "expected_sources")


@dataclass(frozen=True)
class Question:
    id: str
    scenario: str
    category: str
    question: str


def load_questions(path: Path = DATASET) -> list[Question]:
    """Only what generation may see: id, scenario, category and the question text."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return [Question(q["id"], q["scenario"], q["category"], q["question"]) for q in raw]


def load_references(path: Path = DATASET) -> dict[str, dict[str, Any]]:
    """Reference fields for grading; call only after generation."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return {q["id"]: {k: q[k] for k in REFERENCE_FIELDS} for q in raw}
