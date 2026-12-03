"""Unit tests: provenance manifests and their compatibility classification (no Git, network or model access)."""

import subprocess
from types import SimpleNamespace

import pytest
from conftest import make_context, make_documents

from ledger_wizard import provenance
from ledger_wizard.config import Settings
from ledger_wizard.provenance import (
    build_manifest,
    compare_manifests,
    git_state,
    model_artifact,
    package_versions,
    scenario_fingerprints,
    sha256_json,
)

pytestmark = pytest.mark.unit
SC = SimpleNamespace(name="unit", documents=make_documents(), context=make_context())


def manifest(**overrides):
    kw = dict(kind="rag_eval", schema_version=3, scenarios=[SC], prompt="P", tools=[{"name": "t"}],
              pipeline={"name": "standard"}, settings=Settings(), generation="mock",
              retrieval={"mode": "hybrid", "top_k": 5}, embedding={"name": "e", "source": "e", "revision": "r1"},
              reranker={"name": "x", "source": "x", "revision": None}, agent=None)
    return build_manifest(**(kw | overrides))


def test_git_state_records_commit_and_dirty_flag(monkeypatch):
    outputs = iter(["abc123\n", " M file.py\n"])
    monkeypatch.setattr(provenance.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    assert git_state() == {"commit": "abc123", "dirty": True}


def test_git_state_is_unknown_without_git(monkeypatch):
    def fail(*a, **k):
        raise subprocess.SubprocessError("no git")

    monkeypatch.setattr(provenance.subprocess, "run", fail)
    assert git_state() == {"commit": None, "dirty": None}
    m = manifest()
    assert m["unavailable"]["git"] == "Git was not available"


def test_package_versions_record_missing_packages_as_none():
    versions = package_versions(("pydantic", "no-such-package-for-ledgerwizard"))
    assert versions["pydantic"] and versions["no-such-package-for-ledgerwizard"] is None


def test_model_artifacts_read_the_cached_revision_and_never_guess(tmp_path):
    ref = tmp_path / "models--Org--src" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("aa11\n", encoding="utf-8")
    assert model_artifact("Org/name", tmp_path, "Org/src") == {"name": "Org/name", "source": "Org/src",
                                                               "revision": "aa11"}
    assert model_artifact("Org/other", tmp_path)["revision"] is None  # not cached: unknown, not guessed
    assert model_artifact("Org/other", None)["revision"] is None
    assert model_artifact(None, tmp_path) is None


def test_scenario_fingerprints_cover_documents_and_context():
    fp = scenario_fingerprints([SC, SimpleNamespace(name="a", documents=[], context=None)])
    assert list(fp) == ["a", "unit"] and fp["a"]["context"] is None
    changed = SimpleNamespace(name="unit", documents=make_documents()[:2], context=make_context())
    assert scenario_fingerprints([changed])["unit"]["documents"] != fp["unit"]["documents"]
    assert sha256_json([1]) == provenance.sha256_text("[1]")  # the legacy tool_sha256 formula


def test_manifest_separates_recorded_facts_from_unavailable_ones(tmp_path):
    dataset = tmp_path / "q.json"
    dataset.write_text('{"questions": []}', encoding="utf-8")
    m = manifest(dataset=dataset, question_ids=["q1"])
    rec = m["recorded"]
    assert m["report"] == {"kind": "rag_eval", "schema_version": 3} and rec["dataset"]["question_ids"] == ["q1"]
    assert rec["model"]["inference"] == {"thinking": "disabled", "effort": "low", "max_tokens": 2048,
                                         "rag_timeout_s": 60.0, "rag_max_retries": 0}
    assert "model.provider_version" in m["unavailable"] and "reranker.revision" in m["unavailable"]
    assert "embedding.revision" not in m["unavailable"]  # it was recorded
    bare = build_manifest(kind="x", schema_version=1)
    assert bare["recorded"]["model"] is None and bare["recorded"]["pricing"] is None


def test_compatibility_is_verified_incompatible_or_partially_verifiable():
    current = manifest()
    assert compare_manifests(manifest(), current)["status"] == "verified_compatible"
    changed = compare_manifests(manifest(prompt="other"), current)
    assert changed["status"] == "incompatible" and changed["differences"][0]["field"] == "prompt_sha256"
    legacy = {"legacy": True, "recorded": {"prompt_sha256": current["recorded"]["prompt_sha256"],
                                           "model": {"inference": {"thinking": "disabled"}}}}
    partial = compare_manifests(legacy, current)
    assert partial["status"] == "partially_verifiable" and "model.inference.rag_timeout_s" in partial["unverifiable"]
    assert partial["recorded_manifest"] == "derived from legacy report fields"
    absent = compare_manifests(None, current)
    assert (absent["status"], absent["recorded_manifest"]) == ("partially_verifiable", "absent")
    env = compare_manifests(manifest() | {"recorded": manifest()["recorded"] | {"python": "3.0"}}, current)
    assert env["status"] == "verified_compatible" and env["environment_changes"][0]["field"] == "python"
