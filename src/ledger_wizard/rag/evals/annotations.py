"""Structured answer-quality annotations for recorded question-runs, and agreement between annotators.

One ``AnnotationSet`` file holds the grades of one evaluator for one saved report. Each evaluator states its type:

* ``human``: a person graded the answer against the original documents;
* ``assistant_review``: a coding assistant graded it (e.g. the reviews written during development);
* ``unspecified_reviewer``: a review reported to the project without a stated reviewer type;
* ``llm_judge``: an automatic judge (``judge.py``), never ground truth.

Human metrics are computed only from ``human`` sets; other evaluator types are always reported under their own
type, never merged into human figures. Annotations are never invented: an answer nobody graded has no annotation,
and the summary says how many runs remain ungraded.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RUBRIC_VERSION = "answer-quality-v1"
CORRECTNESS = ("correct", "partially_correct", "incorrect", "not_assessable")
EvaluatorType = Literal["human", "assistant_review", "unspecified_reviewer", "llm_judge"]


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    correctness: Literal["correct", "partially_correct", "incorrect", "not_assessable"]
    # ``not_recorded``: the source review did not state this aspect (it is never guessed)
    completeness: Literal["complete", "partial", "incomplete", "not_applicable", "not_recorded"]
    evidence_support: Literal["supported", "partially_supported", "unsupported", "not_applicable", "not_recorded"]
    abstention: Literal["appropriate", "inappropriate", "not_applicable", "not_recorded"]
    explanation: str = Field(max_length=600)


class Evaluator(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: EvaluatorType
    id: str  # who or what graded: a name, "claude-code", a judge model and rubric
    rubric_version: str = RUBRIC_VERSION


class AnnotationSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report: str  # file name of the saved report the annotations grade
    run_label: str  # e.g. "standard top-5"
    evaluator: Evaluator
    source: str  # where the grades come from (a review document, a session, a judge run)
    annotations: list[Annotation]


def load_annotation_set(path: Path) -> AnnotationSet:
    return AnnotationSet.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def load_annotation_dir(directory: Path) -> list[AnnotationSet]:
    """Every ``*.json`` annotation set in a directory (none if it does not exist)."""
    if not Path(directory).is_dir():
        return []
    return [load_annotation_set(p) for p in sorted(Path(directory).glob("*.json"))]


def _rate(n: int, of: int) -> dict[str, Any]:
    return {"n": n, "of": of, "rate": round(n / of, 3) if of else None}


SKIP = ("not_applicable", "not_recorded")


def summarize(annotation_set: AnnotationSet, question_ids: list[str] | None = None) -> dict[str, Any]:
    """Counts per label with denominators (``not_applicable`` / ``not_recorded`` leave a denominator);
    ``question_ids`` (the report's runs) gives the ungraded count."""
    rows = annotation_set.annotations
    assessable = [a for a in rows if a.correctness != "not_assessable"]
    abstention = [a for a in rows if a.abstention not in SKIP]
    graded = {a.question_id for a in rows}
    return {
        "evaluator": annotation_set.evaluator.model_dump(), "run_label": annotation_set.run_label,
        "report": annotation_set.report, "annotated": len(rows),
        "ungraded": None if question_ids is None else len([q for q in question_ids if q not in graded]),
        "correctness": dict(Counter(a.correctness for a in rows)),
        "correct": _rate(sum(a.correctness == "correct" for a in assessable), len(assessable)),
        "correct_or_partial": _rate(sum(a.correctness in ("correct", "partially_correct") for a in assessable),
                                    len(assessable)),
        "complete": _rate(sum(a.completeness == "complete" for a in rows), sum(a.completeness not in SKIP
                                                                                for a in rows)),
        "evidence_supported": _rate(sum(a.evidence_support == "supported" for a in rows),
                                    sum(a.evidence_support not in SKIP for a in rows)),
        "appropriate_abstentions": _rate(sum(a.abstention == "appropriate" for a in abstention), len(abstention)),
    }


def agreement(reference: AnnotationSet, other: AnnotationSet, field: str = "correctness") -> dict[str, Any]:
    """Agreement of ``other`` with ``reference`` on one label, over the question IDs both graded. Pairs where either
    side is ``not_assessable`` / ``not_applicable`` are counted apart and left out of the agreement denominators.
    Cohen's kappa is reported with its pair count; it is undefined (None) when chance agreement is 1."""
    ref = {a.question_id: getattr(a, field) for a in reference.annotations}
    oth = {a.question_id: getattr(a, field) for a in other.annotations}
    shared = sorted(ref.keys() & oth.keys())
    excluded = [q for q in shared if {ref[q], oth[q]} & {"not_assessable", "not_applicable", "not_recorded"}]
    pairs = [(ref[q], oth[q]) for q in shared if q not in excluded]
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n if n else None
    labels = sorted({x for p in pairs for x in p})
    expected = (sum((sum(a == lab for a, _ in pairs) / n) * (sum(b == lab for _, b in pairs) / n) for lab in labels)
                if n else None)
    kappa = None if n == 0 or expected == 1 else round((observed - expected) / (1 - expected), 3)
    confusion = Counter(f"{a}->{b}" for a, b in pairs)
    return {"field": field, "reference": reference.evaluator.model_dump(), "other": other.evaluator.model_dump(),
            "shared_questions": len(shared), "excluded_not_assessable": len(excluded),
            "only_in_reference": len(ref.keys() - oth.keys()), "only_in_other": len(oth.keys() - ref.keys()),
            "pairs": n, "agreement": _rate(sum(a == b for a, b in pairs), n), "cohen_kappa": kappa,
            "confusion": dict(sorted(confusion.items())),
            "note": "small samples: agreement figures describe these pairs only, not a general judge quality"}
