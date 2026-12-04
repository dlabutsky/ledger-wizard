"""Unit tests: provenance manifests and their compatibility classification (no Git, network or model access)."""

import subprocess
from types import SimpleNamespace

import pytest
from conftest import make_context, make_documents
from eval_support import EMBEDDER, EVAL_SCENARIOS, RERANKER, run_eval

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
from ledger_wizard.rag.evaluation import RunConfig, rag_manifest, recorded_manifest, replay_report
from ledger_wizard.rag.generation import ExtractiveMockClient

pytestmark = pytest.mark.unit
SC = SimpleNamespace(name="unit", documents=make_documents(), context=make_context())


def manifest(**overrides):
    kw = dict(
        kind="rag_eval",
        schema_version=3,
        scenarios=[SC],
        prompt="P",
        tools=[{"name": "t"}],
        pipeline={"name": "standard"},
        settings=Settings(),
        generation="mock",
        retrieval={"mode": "hybrid", "top_k": 5, "candidates": 20, "rrf_k": 60, "rerank": True, "context_budget": 3000},
        chunking={"max_tokens": 256},
        embedding={"name": "e", "source": "e", "revision": "r1"},
        reranker={"name": "x", "source": "x", "revision": "r2"},
        agent=None,
    )
    return build_manifest(**(kw | overrides))


def test_git_state_records_commit_and_dirty_flag(monkeypatch):
    outputs = iter(["abc123\n", " M file.py\n", ""])
    monkeypatch.setattr(provenance.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=next(outputs)))
    assert git_state() == {"commit": "abc123", "dirty": True, "modified_tracked": True, "untracked_source_files": 0}
    outputs = iter(["abc123\n", "", "src/ledger_wizard/new_module.py\n"])  # clean tree, one new source file
    assert git_state()["dirty"] is True and git_state.__name__ == "git_state"


def test_git_state_is_unknown_without_git(monkeypatch):
    def fail(*a, **k):
        raise subprocess.SubprocessError("no git")

    monkeypatch.setattr(provenance.subprocess, "run", fail)
    assert git_state() == {"commit": None, "dirty": None, "modified_tracked": None, "untracked_source_files": None}
    m = manifest()
    assert m["unavailable"]["git"] == "Git was not available"


def test_package_versions_record_missing_packages_as_none():
    versions = package_versions(("pydantic", "no-such-package-for-ledgerwizard"))
    assert versions["pydantic"] and versions["no-such-package-for-ledgerwizard"] is None


def test_model_artifacts_record_a_revision_only_when_the_loaded_files_are_determined(tmp_path):
    root = tmp_path / "models--Org--src"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("aa11\n", encoding="utf-8")
    only_ref = model_artifact("Org/name", tmp_path, "Org/src")  # refs/main alone does not identify loaded files
    assert (only_ref["revision"], only_ref["cache_ref_main"], only_ref["revision_basis"]) == (
        None,
        "aa11",
        "no cached snapshot found",
    )
    (root / "snapshots" / "aa11").mkdir(parents=True)
    single = model_artifact("Org/name", tmp_path, "Org/src")
    assert (single["name"], single["source"], single["revision"]) == ("Org/name", "Org/src", "aa11")
    assert single["revision_basis"].startswith("the only cached snapshot")
    (root / "snapshots" / "bb22").mkdir()
    several = model_artifact("Org/name", tmp_path, "Org/src")
    assert several["revision"] is None and several["revision_basis"].startswith("2 cached snapshots")
    (root / "snapshots" / "aa11").rmdir()
    stale = model_artifact("Org/name", tmp_path, "Org/src")
    assert (stale["revision"], stale["revision_basis"]) == (None, "refs/main does not name the cached snapshot")
    assert model_artifact("Org/other", tmp_path)["revision"] is None  # not cached: unknown, not guessed
    assert model_artifact("Org/other", None)["revision_basis"].startswith("the model object does not report")
    assert model_artifact(None, tmp_path)["name"] is None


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
    assert rec["model"]["inference"] == {
        "thinking": "disabled",
        "effort": "low",
        "max_tokens": 2048,
        "rag_timeout_s": 60.0,
        "rag_max_retries": 0,
        "configured_sdk_max_retries": "not_applicable",
    }
    assert "model.provider_version" in m["unavailable"] and "embedding.revision" not in m["unavailable"]
    unknown = manifest(reranker={"name": "x", "source": "x", "revision": None, "revision_basis": "2 snapshots"})
    assert unknown["unavailable"]["reranker.revision"] == "2 snapshots"
    assert manifest(reranker={"name": "x", "revision": None})["unavailable"]["reranker.revision"] == "not verifiable"
    bare = build_manifest(kind="x", schema_version=1)
    assert bare["recorded"]["model"] is None and bare["recorded"]["pricing"] is None


def test_compatibility_is_verified_incompatible_or_partially_verifiable():
    current = manifest()
    assert compare_manifests(manifest(), current)["status"] == "verified_compatible"
    changed = compare_manifests(manifest(prompt="other"), current)
    assert changed["status"] == "incompatible" and changed["differences"][0]["field"] == "prompt_sha256"
    legacy = {
        "legacy": True,
        "recorded": {
            "prompt_sha256": current["recorded"]["prompt_sha256"],
            "model": {"inference": {"thinking": "disabled"}},
        },
    }
    partial = compare_manifests(legacy, current)
    assert partial["status"] == "partially_verifiable" and "model.inference.rag_timeout_s" in partial["unverifiable"]
    assert partial["recorded_manifest"] == "derived from legacy report fields"
    absent = compare_manifests(None, current)
    assert (absent["status"], absent["recorded_manifest"]) == ("partially_verifiable", "absent")
    env = compare_manifests(manifest() | {"recorded": manifest()["recorded"] | {"python": "3.0"}}, current)
    assert env["status"] == "verified_compatible" and env["environment_changes"][0]["field"] == "python"


def test_unknown_current_facts_are_never_verified_and_not_applicable_ones_are_skipped():
    """13.1 F2: a relevant fact unknown *now* (here the reranker revision) makes the result partially verifiable;
    a fact the current run does not use is not applicable; a fact recorded as not applicable but used now differs."""
    unknown_now = manifest(reranker={"name": "x", "source": "x", "revision": None})
    out = compare_manifests(manifest(), unknown_now)
    assert (out["status"], out["unverifiable"]) == ("partially_verifiable", ["reranker.revision"])
    assert (
        "agent.max_llm_calls" in out["not_applicable"]
        and "model.inference.configured_sdk_max_retries" in out["not_applicable"]
    )
    no_reranker = manifest(reranker=None)
    assert "reranker.name" in compare_manifests(no_reranker, no_reranker)["not_applicable"]
    added = compare_manifests(no_reranker, manifest())  # recorded without a reranker, used now
    assert added["status"] == "incompatible" and added["differences"][0] == {
        "field": "reranker.name",
        "recorded": "not_applicable",
        "current": "x",
    }
    live = manifest(generation="live", sdk_max_retries=0)
    retries = compare_manifests(manifest(generation="live", sdk_max_retries=2), live)
    assert retries["status"] == "incompatible" and {d["field"] for d in retries["differences"]} == {
        "model.inference.configured_sdk_max_retries"
    }
    assert compare_manifests(manifest(generation="live", sdk_max_retries=None), live)["unverifiable"] == [
        "model.inference.configured_sdk_max_retries"
    ]
    assert compare_manifests(manifest(), live)["differences"][0]["field"] == "model.generation"
    source = compare_manifests(manifest(embedding={"name": "e", "source": "other", "revision": "r1"}), manifest())
    assert [d["field"] for d in source["differences"]] == ["embedding.source"]


def test_manifest_versions_are_checked():
    current = manifest()
    assert current["manifest_version"] == 3
    old = compare_manifests(manifest() | {"manifest_version": 1}, current)
    assert old["status"] == "verified_compatible" and old["manifest_version"]["supported"]
    future = compare_manifests(manifest() | {"manifest_version": 99}, current)
    assert (future["status"], future["verified_equal"], future["manifest_version"]) == (
        "partially_verifiable",
        0,
        {"recorded": 99, "current": 3, "supported": False},
    )


def test_reports_before_manifests_are_partially_verifiable_never_filled_in(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
    legacy = {k: v for k, v in report.items() if k != "manifest"} | {"git_commit": "v0.6.0-dirty"}
    legacy["settings"] = {k: v for k, v in legacy["settings"].items() if not k.startswith("rag_")}
    m = recorded_manifest(legacy)
    assert m["legacy"] and m["recorded"]["git"] == {"describe": "v0.6.0-dirty", "dirty": True}
    assert "rag_timeout_s" not in m["recorded"]["model"]["inference"] and m["recorded"]["agent"]["max_searches"] == 5
    out = replay_report(legacy, "qdrant", EMBEDDER, RERANKER, EVAL_SCENARIOS, Settings())
    assert out["provenance"]["status"] == "partially_verifiable" and "scenarios" in out["provenance"]["unverifiable"]
    no_git = recorded_manifest(legacy | {"git_commit": None, "config": legacy["config"] | {"rerank": False}})
    assert no_git["recorded"]["git"]["dirty"] is None and no_git["recorded"]["reranker"] is None
    v81 = recorded_manifest(
        legacy
        | {
            "config": {k: v for k, v in legacy["config"].items() if k != "reranker"}
            | {"rerank": "Xenova/ms-marco-MiniLM-L-6-v2"}
        }
    )  # how 8.1 recorded it
    assert v81["recorded"]["retrieval"]["rerank"] is True
    assert v81["recorded"]["reranker"] == {"name": "Xenova/ms-marco-MiniLM-L-6-v2"}


def test_rag_manifests_record_verified_revisions_only_from_the_loaders_cache(tmp_path):
    root = tmp_path / "models--Org--rr"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("cc33", encoding="utf-8")
    (root / "snapshots" / "cc33").mkdir(parents=True)
    reranker = SimpleNamespace(model_name="Org/rr", cache_dir=tmp_path)
    cfg = {"pipeline": "standard", "rerank": True, "generation": "live", "sdk_max_retries": 0, "mode": "hybrid"}
    m = rag_manifest(cfg, Settings(), [], EMBEDDER, reranker)["recorded"]
    assert m["reranker"]["revision"] == "cc33" and m["embedding"]["revision"] is None  # fake embedder: no cache
    assert m["model"]["inference"]["configured_sdk_max_retries"] == 0
    off = rag_manifest(cfg | {"rerank": False, "generation": "mock"}, Settings(), [], SimpleNamespace(), None)
    assert off["recorded"]["reranker"] is None and off["recorded"]["embedding"]["name"] is None
    assert off["recorded"]["model"]["inference"]["configured_sdk_max_retries"] == "not_applicable"


def test_legacy_manifests_keep_unknown_facts_unknown(tmp_path, dataset, stubbed):
    report, _ = run_eval(tmp_path, dataset, RunConfig(pipeline="agentic"), ExtractiveMockClient)
    legacy = {k: v for k, v in report.items() if k != "manifest"}
    legacy["config"] = {k: v for k, v in legacy["config"].items() if k not in ("embedding", "reranker")}
    rec = recorded_manifest(legacy)["recorded"]
    assert rec["embedding"] == {} and rec["reranker"] == {}  # used but not recorded: unknown, not "not applicable"
    assert rec["model"]["inference"]["configured_sdk_max_retries"] == "not_applicable"  # a mock run: no SDK call
    no_rerank = recorded_manifest(legacy | {"config": legacy["config"] | {"rerank": False}})["recorded"]
    assert no_rerank["reranker"] is None
