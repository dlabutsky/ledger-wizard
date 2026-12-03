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

``compare_manifests`` classifies a recorded manifest against the current one as ``verified_compatible``,
``incompatible`` (a compared fact differs) or ``partially_verifiable`` (no compared fact differs, but the recording
lacks some of them). Environment facts (commit, packages, Python) are reported as changes but do not decide
compatibility on their own.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1
REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("anthropic", "langchain-core", "langchain-anthropic", "langgraph", "langgraph-checkpoint-sqlite", "mcp",
            "qdrant-client", "fastembed", "onnxruntime", "rank-bm25", "tokenizers", "pydantic", "opentelemetry-sdk",
            "streamlit")
ALWAYS_UNAVAILABLE = {
    "model.provider_version": "the model name does not establish an immutable provider-side model version or "
                              "serving configuration",
    "pricing.billing": "costs are estimates from configured prices, not provider billing",
}
# Facts that decide whether two runs are comparable, compared leaf by leaf (so an older recording that lacks one
# setting is partially verifiable, not different); environment facts are reported apart.
COMPARED = ("dataset.sha256", "dataset.question_ids", "scenarios", "prompt_sha256", "tools_sha256", "pipeline.name",
            "model.id", "model.inference.thinking", "model.inference.effort", "model.inference.max_tokens",
            "model.inference.rag_timeout_s", "model.inference.rag_max_retries", "embedding.name",
            "embedding.revision", "reranker.name", "reranker.revision", "retrieval.mode", "retrieval.top_k",
            "retrieval.candidates", "retrieval.rrf_k", "retrieval.rerank", "retrieval.context_budget", "chunking",
            "agent.max_llm_calls", "agent.max_searches", "agent.token_budget")
ENVIRONMENT = ("git.commit", "git.dirty", "python", "packages", "pricing.prices")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    """Same formula as the ``tool_sha256`` of reports written since 8.1, so legacy fingerprints stay comparable."""
    return sha256_text(json.dumps(value, sort_keys=True))


def git_state(repo: Path = REPO) -> dict[str, Any]:
    """Commit and dirty flag of the working tree, or None for each when Git is not available."""
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def model_artifact(name: str | None, cache_dir: Path | None, source: str | None = None) -> dict[str, Any] | None:
    """A cached Hugging Face model's identity: its name, the repository the files come from (``source``, e.g.
    FastEmbed's quantized ONNX export) and the snapshot revision the cache resolves ``main`` to. The revision is
    None when the cache does not record it (it is never guessed)."""
    if not name:
        return None
    repo, revision = source or name, None
    if cache_dir is not None:
        ref = Path(cache_dir) / f"models--{repo.replace('/', '--')}" / "refs" / "main"
        if ref.is_file():
            revision = ref.read_text(encoding="utf-8").strip() or None
    return {"name": name, "source": repo, "revision": revision}


def scenario_fingerprints(scenarios: Any) -> dict[str, dict[str, str | None]]:
    """Per scenario: SHA-256 over its documents (id, type, text) and over its accounting context (None when the
    scenario object carries no accounting context)."""
    def context(s: Any) -> str | None:
        ctx = getattr(s, "context", None)
        return None if ctx is None else sha256_json(ctx.model_dump(mode="json"))

    return {s.name: {"documents": sha256_json([[d.doc_id, d.doc_type, d.text] for d in s.documents]),
                     "context": context(s)} for s in sorted(scenarios, key=lambda s: s.name)}


def build_manifest(*, kind: str, schema_version: int, dataset: Path | None = None,
                   question_ids: list[str] | None = None, scenarios: Any = (), prompt: str | None = None,
                   tools: Any = None, pipeline: dict[str, Any] | None = None, settings: Any = None,
                   generation: str | None = None, model: str | None = None, embedding: dict[str, Any] | None = None,
                   reranker: dict[str, Any] | None = None, retrieval: dict[str, Any] | None = None,
                   chunking: dict[str, Any] | None = None, agent: dict[str, Any] | None = None) -> dict[str, Any]:
    """The current run's provenance. Fields that do not apply are None; facts that could not be observed are
    listed in ``unavailable`` with a reason."""
    unavailable = dict(ALWAYS_UNAVAILABLE)
    git = git_state()
    if git["commit"] is None:
        unavailable["git"] = "Git was not available"
    for label, artifact in (("embedding", embedding), ("reranker", reranker)):
        if artifact and artifact.get("revision") is None:
            unavailable[f"{label}.revision"] = "the model cache does not record a revision for this model"
    recorded = {
        "git": git, "python": platform.python_version(), "packages": package_versions(),
        "dataset": None if dataset is None else {"name": Path(dataset).name,
                                                 "sha256": sha256_text(Path(dataset).read_text(encoding="utf-8")),
                                                 "question_ids": list(question_ids or [])},
        "scenarios": scenario_fingerprints(scenarios),
        "prompt_sha256": None if prompt is None else sha256_text(prompt),
        "tools_sha256": None if tools is None else sha256_json(tools),
        "pipeline": pipeline,
        "model": None if settings is None else {
            "id": model or settings.model, "generation": generation,
            "inference": {"thinking": settings.thinking, "effort": settings.effort, "max_tokens": settings.max_tokens,
                          "rag_timeout_s": settings.rag_timeout_s, "rag_max_retries": settings.rag_max_retries}},
        "embedding": embedding, "reranker": reranker, "retrieval": retrieval, "chunking": chunking, "agent": agent,
        "pricing": None if settings is None else {
            "prices": {"input_per_mtok": settings.price_in_per_mtok, "output_per_mtok": settings.price_out_per_mtok},
            "note": "used for estimated costs only"},
    }
    return {"manifest_version": MANIFEST_VERSION, "report": {"kind": kind, "schema_version": schema_version},
            "recorded": recorded, "unavailable": unavailable}


_MISSING = object()


def _get(tree: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(tree, dict) or part not in tree:
            return _MISSING
        tree = tree[part]
    return tree


def compare_manifests(recorded: dict[str, Any] | None, current: dict[str, Any],
                      fields: tuple[str, ...] = COMPARED) -> dict[str, Any]:
    """Classify a recorded manifest against the current one (see the module docstring). A field that the current
    run does not use (None now) is not compared."""
    rec = (recorded or {}).get("recorded", {})
    cur = current["recorded"]
    differences, unverifiable = [], []
    for path in fields:
        now = _get(cur, path)
        if now is _MISSING or now is None:
            continue
        then = _get(rec, path)
        if then is _MISSING or then is None:
            unverifiable.append(path)
        elif then != now:
            differences.append({"field": path, "recorded": then, "current": now})
    environment = [{"field": p, "recorded": None if _get(rec, p) is _MISSING else _get(rec, p),
                    "current": None if _get(cur, p) is _MISSING else _get(cur, p)}
                   for p in ENVIRONMENT if _get(rec, p) != _get(cur, p)]
    status = "incompatible" if differences else ("partially_verifiable" if unverifiable or recorded is None
                                                 else "verified_compatible")
    return {"status": status, "differences": differences, "unverifiable": unverifiable,
            "environment_changes": environment,
            "recorded_manifest": "present" if recorded and not recorded.get("legacy") else (
                "derived from legacy report fields" if recorded else "absent")}
