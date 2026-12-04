"""Structured answer-quality annotations for recorded question-runs, and agreement between annotators.

One ``AnnotationSet`` file holds the grades of one evaluator for one saved report. Each evaluator states its type:

* ``human``: a person graded the answer against the original documents;
* ``assistant_review``: an AI assistant graded it (Claude Code during development, or ChatGPT's independent
  reviews), each under its own evaluator id; different assistants are never merged;
* ``unspecified_reviewer``: a review reported without a stated reviewer (kept readable; none in use now);
* ``llm_judge``: an automatic judge (``judge.py``), never ground truth.

Human metrics are computed only from ``human`` sets; other evaluator types are always reported under their own
type, never merged into human figures. Annotations are never invented: an answer nobody graded has no annotation,
and the summary says how many runs remain ungraded. A human *approval* in the review workflow is a
``WorkflowDecision``, not an answer-quality grade.

Identity (13.1): a set may carry the SHA-256 of the report file it grades (``report_sha256``) and each annotation
the fingerprint of the graded candidate (``candidate_sha256``: question id, question text and the recorded answer).
``check_identity`` and ``agreement`` refuse annotations whose fingerprints contradict the report or each other;
sets without fingerprints (older transcriptions) are *partially verifiable* (joined by report name and question
id only). Duplicate question ids in a set are rejected; ids the report does not contain are excluded.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RUBRIC_VERSION = "answer-quality-v1"
CORRECTNESS = ("correct", "partially_correct", "incorrect", "not_assessable")
EvaluatorType = Literal["human", "assistant_review", "unspecified_reviewer", "llm_judge"]


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    # ``not_recorded``: the source names the case but states no correctness grade (never inferred from totals)
    correctness: Literal["correct", "partially_correct", "incorrect", "not_assessable", "not_recorded"]
    # ``not_recorded``: the source review did not state this aspect (it is never guessed)
    completeness: Literal["complete", "partial", "incomplete", "not_applicable", "not_recorded"]
    evidence_support: Literal["supported", "partially_supported", "unsupported", "not_applicable", "not_recorded"]
    abstention: Literal["appropriate", "inappropriate", "not_applicable", "not_recorded"]
    explanation: str = Field(max_length=600)
    candidate_sha256: str | None = None  # fingerprint of the graded candidate (``candidate_fingerprint``)


class Evaluator(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: EvaluatorType
    id: str  # who or what graded: a name, "claude-code", a judge model and rubric
    rubric_version: str = RUBRIC_VERSION


class StatedTotals(BaseModel):
    """Totals a review stated for a whole run without per-question grades (13.2). They are reported as stated and
    never converted into per-question annotations."""
    model_config = ConfigDict(extra="forbid")
    correct: int
    of: int
    basis: str


class AnnotationSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report: str  # file name of the saved report the annotations grade
    run_label: str  # e.g. "standard top-5"
    evaluator: Evaluator
    source: str  # where the grades come from (a review document, a session, a judge run)
    annotations: list[Annotation]
    report_sha256: str | None = None  # SHA-256 of the report file (``report_fingerprint``); None: not recorded
    stated_totals: StatedTotals | None = None  # aggregate stated by the source, when it graded no individual rows

    @model_validator(mode="after")
    def _unique_questions(self) -> AnnotationSet:
        ids = [a.question_id for a in self.annotations]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate annotations for question ids: {', '.join(duplicates)}")
        return self


class WorkflowDecision(BaseModel):
    """A human decision in the review workflow (approve or reject a paused candidate). It records who submitted the
    decision and what it relied on; it is not an answer-quality grade and never counts as a human annotation."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["workflow_decision"] = "workflow_decision"
    report: str
    question_id: str
    decision: Literal["approve", "reject"]
    submitted_by: str
    basis: str  # what the decision relied on (e.g. an assistant review the person forwarded)
    reason: str
    thread_id: str = ""
    checkpoint_id: str = ""
    review_id: str = ""


def _load_dir(directory: Path, load: Any, errors: list[str] | None) -> list[Any]:
    """Load every ``*.json`` file of a directory; with ``errors``, a malformed file is reported there and skipped."""
    if not Path(directory).is_dir():
        return []
    out = []
    for p in sorted(Path(directory).glob("*.json")):
        try:
            out.append(load(p))
        except (OSError, ValueError) as exc:  # JSON and validation errors are ValueErrors
            if errors is None:
                raise
            errors.append(f"{p.name}: {type(exc).__name__}: {str(exc).splitlines()[0]}")
    return out


def load_decision_dir(directory: Path, errors: list[str] | None = None) -> list[WorkflowDecision]:
    """Every ``*.json`` workflow decision in a directory (none if it does not exist)."""
    return _load_dir(directory, lambda p: WorkflowDecision.model_validate(json.loads(p.read_text(encoding="utf-8"))),
                     errors)


def report_fingerprint(path: Path) -> str:
    """SHA-256 of a saved report file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_fingerprint(question_id: str, question: str, answer: Any) -> str:
    """SHA-256 of what a grade is about: the question and the recorded candidate answer (status, text, citations)."""
    return hashlib.sha256(json.dumps({"id": question_id, "question": question, "answer": answer}, sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def report_candidates(report: dict[str, Any]) -> dict[str, str]:
    """Candidate fingerprints of a saved RAG evaluation report, by question id."""
    return {e["id"]: candidate_fingerprint(e["id"], e["question"], e["result"].get("answer"))
            for e in report["questions"]}


def check_identity(annotation_set: AnnotationSet, candidates: dict[str, str],
                   report_sha256: str | None = None) -> dict[str, Any]:
    """Whether a set grades this report's actual candidates: ``verified`` (report and every candidate fingerprint
    match), ``partially_verifiable`` (fingerprints missing) or ``incompatible`` (a fingerprint contradicts the
    report). Annotations for question ids the report does not contain are listed in ``unknown_question_ids``."""
    problems, unknown, missing = [], [], 0
    if annotation_set.report_sha256 and report_sha256 and annotation_set.report_sha256 != report_sha256:
        problems.append("report fingerprint differs: the annotations grade another version of the report")
    for a in annotation_set.annotations:
        if a.question_id not in candidates:
            unknown.append(a.question_id)
        elif a.candidate_sha256 is None:
            missing += 1
        elif a.candidate_sha256 != candidates[a.question_id]:
            problems.append(f"{a.question_id}: candidate fingerprint differs")
    complete = bool(annotation_set.report_sha256 and report_sha256) and missing == 0
    status = "incompatible" if problems else ("verified" if complete else "partially_verifiable")
    return {"status": status, "problems": problems, "unknown_question_ids": unknown,
            "annotations_without_candidate_fingerprint": missing}


def load_annotation_set(path: Path) -> AnnotationSet:
    return AnnotationSet.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def load_annotation_dir(directory: Path, errors: list[str] | None = None) -> list[AnnotationSet]:
    """Every ``*.json`` annotation set in a directory (none if it does not exist)."""
    return _load_dir(directory, load_annotation_set, errors)


def _rate(n: int, of: int) -> dict[str, Any]:
    return {"n": n, "of": of, "rate": round(n / of, 3) if of else None}


SKIP = ("not_applicable", "not_recorded")


def summarize(annotation_set: AnnotationSet, question_ids: list[str] | None = None) -> dict[str, Any]:
    """Counts per label with denominators (``not_applicable`` / ``not_recorded`` leave a denominator);
    ``question_ids`` (the report's runs) gives the ungraded count and excludes annotations for unknown ids."""
    rows = [a for a in annotation_set.annotations if question_ids is None or a.question_id in question_ids]
    assessable = [a for a in rows if a.correctness not in ("not_assessable", "not_recorded")]
    abstention = [a for a in rows if a.abstention not in SKIP]
    graded = {a.question_id for a in rows}
    return {
        "evaluator": annotation_set.evaluator.model_dump(), "run_label": annotation_set.run_label,
        "report": annotation_set.report, "annotated": len(rows),
        "excluded_unknown_ids": len(annotation_set.annotations) - len(rows),
        "stated_totals": None if annotation_set.stated_totals is None else annotation_set.stated_totals.model_dump(),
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


def agreement(reference: AnnotationSet, other: AnnotationSet, field: str = "correctness",
              question_ids: list[str] | None = None) -> dict[str, Any]:
    """Agreement of ``other`` with ``reference`` on one label, over the candidates both graded. Pairs where either
    side is ``not_assessable`` / ``not_applicable`` are counted apart and left out of the agreement denominators.
    Cohen's kappa is reported with its pair count; it is undefined (None) when chance agreement is 1.

    Both sets must grade the same report (name, and fingerprint when both recorded one) and, per question, the same
    candidate (when both recorded its fingerprint); otherwise ``ValueError``. ``question_ids`` (the report's runs)
    excludes annotations for unknown ids. ``identity`` is ``verified`` only when every compared pair is backed by
    matching report and candidate fingerprints."""
    if reference.report != other.report:
        raise ValueError(f"annotation sets grade different reports: {reference.report} vs {other.report}")
    if reference.report_sha256 and other.report_sha256 and reference.report_sha256 != other.report_sha256:
        raise ValueError("annotation sets grade different versions of the report (report fingerprints differ)")
    def known(q: str) -> bool:
        return question_ids is None or q in question_ids

    ref_rows = {a.question_id: a for a in reference.annotations if known(a.question_id)}
    oth_rows = {a.question_id: a for a in other.annotations if known(a.question_id)}
    shared = sorted(ref_rows.keys() & oth_rows.keys())
    for q in shared:
        a, b = ref_rows[q].candidate_sha256, oth_rows[q].candidate_sha256
        if a and b and a != b:
            raise ValueError(f"{q}: the two sets grade different candidate answers (fingerprints differ)")
    backed = bool(reference.report_sha256 and other.report_sha256) and all(
        ref_rows[q].candidate_sha256 and oth_rows[q].candidate_sha256 for q in shared)
    ref = {q: getattr(a, field) for q, a in ref_rows.items()}
    oth = {q: getattr(a, field) for q, a in oth_rows.items()}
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
            "identity": "verified" if backed else "partially_verifiable",
            "shared_questions": len(shared), "excluded_not_assessable": len(excluded),
            "only_in_reference": len(ref.keys() - oth.keys()), "only_in_other": len(oth.keys() - ref.keys()),
            "pairs": n, "agreement": _rate(sum(a == b for a, b in pairs), n), "cohen_kappa": kappa,
            "confusion": dict(sorted(confusion.items())),
            "note": "small samples: agreement figures describe these pairs only, not a general judge quality"}
