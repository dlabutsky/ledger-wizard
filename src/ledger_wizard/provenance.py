"""Versioned provenance manifests for evaluation reports and accounting traces (Checkpoint 13).

A manifest records the inputs that decide whether two runs are comparable, as facts observed at run time:

* report schema, Git commit and whether the working tree was dirty, Python and dependency versions;
* dataset fingerprint and question IDs; scenario document and accounting-context fingerprints;
* prompt and tool-schema fingerprints; pipeline, generation and agent configuration;
* model identifier and inference settings; embedding and reranker names with their cached artifact revisions;
* retrieval and chunking settings; the prices used for cost *estimates*.

Anything that could not be observed is listed under ``unavailable`` with a reason, never filled in. In particular a
model name does not establish an immutable provider-side model version, and reports written before manifests
existed are not given current values for what they did not record.

``compare_manifests`` classifies a recorded manifest against the current one, fact by fact:

* **not applicable**: the current run does not use the fact (an explicit ``not_applicable`` leaf, or a section that
  is None, e.g. agent limits for Standard RAG, a reranker when reranking is off, the dataset during a replay);
* **known and equal** / **known and different**;
* **unknown**: missing or None on either side (an older recording, or a fact the current run cannot observe).

Any difference makes the result ``incompatible``; otherwise any unknown fact (or an unsupported manifest version)
makes it ``partially_verifiable``; only when every applicable fact is known and equal is it ``verified_compatible``.
Environment facts (commit, packages, Python, prices) are reported as changes but do not decide compatibility.

Model artifacts (13.1): a Hugging Face cache's ``refs/main`` names the cache's current snapshot, not the files a
loader opened. A revision is therefore recorded only when the model object reports the cache it was loaded from
and that cache holds exactly one snapshot of the repository, the one ``refs/main`` names; otherwise it is None
(unknown) with the reason under ``unavailable``. Provider-side model identity stays unavailable.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 3  # 2 (13.1): artifact revisions, explicit not-applicable facts; 3 (13.2): configured vs observed
SUPPORTED_MANIFEST_VERSIONS = (1, 2, 3)  # SDK retries, untracked source files in the Git state
NOT_APPLICABLE = "not_applicable"
REPO = Path(__file__).resolve().parents[2]
PACKAGES = (
    "anthropic",
    "langchain-core",
    "langchain-anthropic",
    "langgraph",
    "langgraph-checkpoint-sqlite",
    "mcp",
    "qdrant-client",
    "fastembed",
    "onnxruntime",
    "rank-bm25",
    "tokenizers",
    "pydantic",
    "opentelemetry-sdk",
    "streamlit",
)
ALWAYS_UNAVAILABLE = {
    "model.provider_version": "the model name does not establish an immutable provider-side model version or "
    "serving configuration",
    "pricing.billing": "costs are estimates from configured prices, not provider billing",
}
# Facts that decide whether two runs are comparable, compared leaf by leaf (so an older recording that lacks one
# setting is partially verifiable, not different); environment facts are reported apart.
COMPARED = (
    "dataset.sha256",
    "dataset.question_ids",
    "scenarios",
    "prompt_sha256",
    "tools_sha256",
    "pipeline.name",
    "model.id",
    "model.generation",
    "model.inference.thinking",
    "model.inference.effort",
    "model.inference.max_tokens",
    "model.inference.rag_timeout_s",
    "model.inference.rag_max_retries",
    "model.inference.configured_sdk_max_retries",
    "embedding.name",
    "embedding.source",
    "embedding.revision",
    "reranker.name",
    "reranker.source",
    "reranker.revision",
    "retrieval.mode",
    "retrieval.top_k",
    "retrieval.candidates",
    "retrieval.rrf_k",
    "retrieval.rerank",
    "retrieval.context_budget",
    "chunking",
    "agent.max_llm_calls",
    "agent.max_searches",
    "agent.token_budget",
)
ENVIRONMENT = ("git.commit", "git.dirty", "python", "packages", "pricing.prices")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    """Same formula as the ``tool_sha256`` of reports written since 8.1, so legacy fingerprints stay comparable."""
    return sha256_text(json.dumps(value, sort_keys=True))


SOURCE_PATHS = ("src", "app.py", "evaluation", "data", "pyproject.toml", "uv.lock")


def git_state(repo: Path = REPO) -> dict[str, Any]:
    """Commit, modified tracked files and untracked files under the source paths (``SOURCE_PATHS``: a new module
    that is not added yet still changes what runs), or None for each when Git is not available. ``dirty`` is true
    when either kind exists."""

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10, check=True
            ).stdout.strip()
        except OSError, subprocess.SubprocessError:
            return None

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *SOURCE_PATHS)
    count = None if untracked is None else len([line for line in untracked.splitlines() if line.strip()])
    return {
        "commit": commit,
        "dirty": None if status is None or count is None else bool(status) or count > 0,
        "modified_tracked": None if status is None else bool(status),
        "untracked_source_files": count,
    }


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def model_artifact(name: str | None, cache_dir: Path | None, source: str | None = None) -> dict[str, Any]:
    """A cached Hugging Face model's identity: its name, the repository the files come from (``source``, e.g.
    FastEmbed's quantized ONNX export), the cache's ``refs/main`` (observed, not identity) and the ``revision`` of
    the loaded files, set only when verifiable (see the module docstring; never guessed). ``cache_dir`` is the
    cache the loader was given (None: not reported)."""
    if not name:
        return {
            "name": None,
            "source": None,
            "revision": None,
            "cache_ref_main": None,
            "revision_basis": "the model name was not reported",
        }
    repo = source or name
    if cache_dir is None:
        return {
            "name": name,
            "source": repo,
            "revision": None,
            "cache_ref_main": None,
            "revision_basis": "the model object does not report the cache it was loaded from",
        }
    root = Path(cache_dir) / f"models--{repo.replace('/', '--')}"
    ref = root / "refs" / "main"
    ref_main = (ref.read_text(encoding="utf-8").strip() or None) if ref.is_file() else None
    snapshots = (
        sorted(d.name for d in (root / "snapshots").iterdir() if d.is_dir()) if (root / "snapshots").is_dir() else []
    )
    if ref_main is not None and snapshots == [ref_main]:
        return {
            "name": name,
            "source": repo,
            "revision": ref_main,
            "cache_ref_main": ref_main,
            "revision_basis": "the only cached snapshot, named by refs/main, in the cache the loader was given",
        }
    why = (
        f"{len(snapshots)} cached snapshots; which one was loaded is not verified"
        if len(snapshots) > 1
        else "refs/main does not name the cached snapshot"
        if snapshots
        else "no cached snapshot found"
    )
    return {"name": name, "source": repo, "revision": None, "cache_ref_main": ref_main, "revision_basis": why}


def scenario_fingerprints(scenarios: Any) -> dict[str, dict[str, str | None]]:
    """Per scenario: SHA-256 over its documents (id, type, text) and over its accounting context (None when the
    scenario object carries no accounting context)."""

    def context(s: Any) -> str | None:
        ctx = getattr(s, "context", None)
        return None if ctx is None else sha256_json(ctx.model_dump(mode="json"))

    return {
        s.name: {"documents": sha256_json([[d.doc_id, d.doc_type, d.text] for d in s.documents]), "context": context(s)}
        for s in sorted(scenarios, key=lambda s: s.name)
    }


def build_manifest(
    *,
    kind: str,
    schema_version: int,
    dataset: Path | None = None,
    question_ids: list[str] | None = None,
    scenarios: Any = (),
    prompt: str | None = None,
    tools: Any = None,
    pipeline: dict[str, Any] | None = None,
    settings: Any = None,
    generation: str | None = None,
    model: str | None = None,
    embedding: dict[str, Any] | None = None,
    reranker: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    chunking: dict[str, Any] | None = None,
    agent: dict[str, Any] | None = None,
    sdk_max_retries: Any = NOT_APPLICABLE,
) -> dict[str, Any]:
    """The current run's provenance. Sections that do not apply are None; facts that could not be observed are
    None and listed in ``unavailable`` with a reason. ``sdk_max_retries`` is the *configured* SDK retry setting of
    live model calls (``NOT_APPLICABLE`` without live calls, None if unknown); the setting observed on the client is
    added by the caller once a client exists (``observed_sdk_max_retries``), never assumed."""
    unavailable = dict(ALWAYS_UNAVAILABLE)
    git = git_state()
    if git["commit"] is None:
        unavailable["git"] = "Git was not available"
    for label, artifact in (("embedding", embedding), ("reranker", reranker)):
        if artifact and artifact.get("revision") is None:
            unavailable[f"{label}.revision"] = artifact.get("revision_basis") or "not verifiable"
    recorded = {
        "git": git,
        "python": platform.python_version(),
        "packages": package_versions(),
        "dataset": None
        if dataset is None
        else {
            "name": Path(dataset).name,
            "sha256": sha256_text(Path(dataset).read_text(encoding="utf-8")),
            "question_ids": list(question_ids or []),
        },
        "scenarios": scenario_fingerprints(scenarios),
        "prompt_sha256": None if prompt is None else sha256_text(prompt),
        "tools_sha256": None if tools is None else sha256_json(tools),
        "pipeline": pipeline,
        "model": None
        if settings is None
        else {
            "id": model or settings.model,
            "generation": generation,
            "inference": {
                "thinking": settings.thinking,
                "effort": settings.effort,
                "max_tokens": settings.max_tokens,
                "rag_timeout_s": settings.rag_timeout_s,
                "rag_max_retries": settings.rag_max_retries,
                "configured_sdk_max_retries": sdk_max_retries,
            },
        },
        "embedding": embedding,
        "reranker": reranker,
        "retrieval": retrieval,
        "chunking": chunking,
        "agent": agent,
        "pricing": None
        if settings is None
        else {
            "prices": {"input_per_mtok": settings.price_in_per_mtok, "output_per_mtok": settings.price_out_per_mtok},
            "note": "used for estimated costs only",
        },
    }
    return {
        "manifest_version": MANIFEST_VERSION,
        "report": {"kind": kind, "schema_version": schema_version},
        "recorded": recorded,
        "unavailable": unavailable,
    }


_MISSING = object()
_NA = object()


def _get(tree: Any, path: str) -> Any:
    """A leaf value; ``_NA`` when a section on the way is None or the leaf says ``not_applicable``; ``_MISSING`` when
    the fact is absent or None (unknown)."""
    for part in path.split("."):
        if tree is None:
            return _NA
        if not isinstance(tree, dict) or part not in tree:
            return _MISSING
        tree = tree[part]
    if tree == NOT_APPLICABLE:
        return _NA
    return _MISSING if tree is None else tree


def compare_manifests(
    recorded: dict[str, Any] | None, current: dict[str, Any], fields: tuple[str, ...] = COMPARED
) -> dict[str, Any]:
    """Classify a recorded manifest against the current one (see the module docstring)."""
    rec = (recorded or {}).get("recorded", {})
    cur = current["recorded"]
    version = None if recorded is None or recorded.get("legacy") else recorded.get("manifest_version")
    supported = recorded is None or bool(recorded.get("legacy")) or version in SUPPORTED_MANIFEST_VERSIONS
    differences, unverifiable, not_applicable, equal = [], [], [], []
    for path in fields if supported else ():
        now, then = _get(cur, path), _get(rec, path)
        if now is _NA:  # the current run does not use this fact
            not_applicable.append(path)
        elif now is _MISSING or then is _MISSING:
            unverifiable.append(path)
        elif then is _NA or then != now:  # e.g. recorded without a reranker, used now
            differences.append({"field": path, "recorded": NOT_APPLICABLE if then is _NA else then, "current": now})
        else:
            equal.append(path)

    def raw(tree: Any, path: str) -> Any:
        value = _get(tree, path)
        return None if value is _MISSING or value is _NA else value

    environment = [
        {"field": p, "recorded": raw(rec, p), "current": raw(cur, p)} for p in ENVIRONMENT if raw(rec, p) != raw(cur, p)
    ]
    status = (
        "incompatible"
        if differences
        else ("partially_verifiable" if unverifiable or recorded is None or not supported else "verified_compatible")
    )
    return {
        "status": status,
        "differences": differences,
        "unverifiable": unverifiable,
        "not_applicable": not_applicable,
        "verified_equal": len(equal),
        "manifest_version": {"recorded": version, "current": current.get("manifest_version"), "supported": supported},
        "environment_changes": environment,
        "recorded_manifest": "present"
        if recorded and not recorded.get("legacy")
        else ("derived from legacy report fields" if recorded else "absent"),
    }
