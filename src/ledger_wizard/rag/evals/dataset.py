"""The RAG question set (``evaluation/rag_questions.json``).

``load_questions`` returns only what generation may see (id, scenario, category, question). ``load_references``
returns the reference fields and is called only after all generations of a run have finished (for grading,
annotation and judging); the answering pipeline never receives them. ``resolve_references`` (13.1) checks that the
references used to re-analyse a saved report are the ones it was graded with, or labels a deliberate regrading.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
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


def _raw_questions(path: Path) -> list[dict[str, Any]]:
    """The dataset's questions; a repeated id is refused (it would overwrite a reference or a grade)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    ids = [q["id"] for q in raw]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"the dataset {Path(path).name} repeats question ids: {', '.join(duplicates)}")
    return raw


def load_questions(path: Path = DATASET) -> list[Question]:
    """Only what generation may see: id, scenario, category and the question text."""
    return [Question(q["id"], q["scenario"], q["category"], q["question"]) for q in _raw_questions(path)]


def load_references(path: Path = DATASET) -> dict[str, dict[str, Any]]:
    """Reference fields for grading; call only after generation."""
    return {q["id"]: {k: q[k] for k in REFERENCE_FIELDS} for q in _raw_questions(path)}


# ------------------------------------------------------------------ reference integrity (Checkpoint 13.1)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReferenceMismatch(ValueError):
    """The references a report was graded with cannot be shown to be the ones supplied now."""


class GitHistory:
    """Earlier versions of the dataset file, read from Git (read-only; empty when Git or the file is unavailable)."""

    def __init__(self, path: Path = DATASET, repo: Path = REPO):
        self.repo = repo
        try:
            self.relative = Path(path).resolve().relative_to(repo.resolve()).as_posix()
        except ValueError:
            self.relative = None

    def _git(self, *args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(self.repo), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
                check=True,
            ).stdout
        except OSError, subprocess.SubprocessError:
            return None

    def at_commit(self, commit: str) -> str | None:
        """The file's text at ``commit``, or None."""
        return None if self.relative is None else self._git("show", f"{commit}:{self.relative}")

    def by_sha256(self, digest: str) -> tuple[str, str] | None:
        """(commit, text) of the committed version whose SHA-256 is ``digest``, or None."""
        log = None if self.relative is None else self._git("log", "--format=%H", "--", self.relative)
        for commit in (log or "").split():
            text = self.at_commit(commit)
            if text is not None and sha256_text(text) == digest:
                return commit, text
        return None


def recorded_dataset_sha256(report: dict[str, Any]) -> str | None:
    manifest = ((report.get("manifest") or {}).get("recorded") or {}).get("dataset") or {}
    return report.get("dataset_sha256") or manifest.get("sha256")


def resolve_references(
    report: dict[str, Any], dataset: Path = DATASET, regrade: bool = False, history: Any = None
) -> dict[str, Any]:
    """The references to grade a saved report with, and how they are known to be the right ones.

    ``status``:

    * ``original``: the supplied dataset has the fingerprint the report recorded;
    * ``original_from_git``: the recorded fingerprint matches an earlier committed version (used instead);
    * ``original_via_recorded_commit``: no fingerprint, but the report recorded a clean commit whose dataset is used;
    * ``regraded``: the references changed and ``regrade`` was requested: an intentional regrading under the
      supplied version, not a reproduction of the original evaluation;
    * ``unverifiable``: no fingerprint and no clean commit: graded under the supplied version, labelled.

    A changed dataset without ``regrade`` raises ``ReferenceMismatch``. In every case each question must keep its
    identity (same id, scenario and question text) in the reference version; otherwise it is excluded (an unknown
    id, or an id reused for another question), never matched by id alone."""
    supplied = Path(dataset).read_text(encoding="utf-8")
    current = sha256_text(supplied)
    recorded = recorded_dataset_sha256(report)
    commit = report.get("git_commit") or ""
    text, status, version = supplied, "original", None
    if recorded is not None and recorded != current:
        found = history.by_sha256(recorded) if history else None
        if found:
            (version, text), status = found, "original_from_git"
        elif regrade:
            status = "regraded"
        else:
            raise ReferenceMismatch(
                f"the reference dataset changed since this report was graded (recorded {recorded[:12]}, supplied "
                f"{current[:12]}) and the recorded version is not available; regrade explicitly to grade it under "
                "the supplied references"
            )
    elif recorded is None:
        clean = commit and commit != "unknown" and not commit.endswith("-dirty")
        at = history.at_commit(commit) if (history and clean) else None
        if at is not None:
            text, status, version = at, "original_via_recorded_commit", commit
        else:
            status = "unverifiable"
    raw = json.loads(text)["questions"]
    ids = [q["id"] for q in raw]
    if len(ids) != len(set(ids)):
        raise ReferenceMismatch("the reference dataset repeats a question id")
    by_id = {q["id"]: q for q in raw}
    references, excluded = {}, []
    for e in report["questions"]:
        q = by_id.get(e["id"])
        if q is None:
            excluded.append({"id": e["id"], "reason": "unknown question id in the reference version"})
        elif (q["scenario"], q["question"]) != (e["scenario"], e["question"]):
            excluded.append({"id": e["id"], "reason": "question id reused for a different question"})
        else:
            references[e["id"]] = {k: q[k] for k in REFERENCE_FIELDS}
    return {
        "status": status,
        "recorded_sha256": recorded,
        "reference_sha256": sha256_text(text),
        "supplied_sha256": current,
        "version": version,
        "references": references,
        "excluded": excluded,
    }
