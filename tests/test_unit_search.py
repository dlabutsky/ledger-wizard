"""Unit tests: RRF fusion, the retrieval pipeline (dense / BM25 / hybrid / rerank) and the reranker wrapper.

Qdrant-backed retrieval (search_documents, load_chunks) and BM25 scoring are replaced by doubles here;
they have their own unit tests. The cross-encoder wrapper runs against a fake FastEmbed class.
"""

from types import SimpleNamespace

import pytest
from conftest import FakeEmbedder
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from ledger_wizard.retrieval import rerank, search
from ledger_wizard.retrieval.search import RankedHit, retrieve, rrf_scores
from ledger_wizard.retrieval.store import SearchHit

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------------------ RRF


def test_rrf_sums_reciprocal_ranks_with_constant_k():
    fused = rrf_scores([["a", "b", "c"], ["b", "d"]], k=60)
    assert fused == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 63, "d": 1 / 62})
    assert max(fused, key=fused.get) == "b"  # agreement of two retrievers beats one first place


def test_rrf_small_k_rewards_top_ranks_more():
    assert rrf_scores([["a"], ["x", "y", "a"]], k=1)["a"] == pytest.approx(1 / 2 + 1 / 4)


def test_rrf_counts_a_repeated_id_once_per_ranking_and_handles_empty_lists():
    assert rrf_scores([["a", "a", "b"], []], k=10) == pytest.approx({"a": 1 / 11, "b": 1 / 13})


@pytest.mark.parametrize("k", [0, -5])
def test_rrf_constant_must_be_positive(k):
    with pytest.raises(ValueError, match="at least 1"):
        rrf_scores([["a"]], k)


# ------------------------------------------------------------------------- pipeline


def hit(doc_id, score, chunk=0, doc_type="memo", text=None):
    return SearchHit(score, "s1", doc_id, doc_type, chunk, 0, 5, text or f"text of {doc_id}", 4)


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def score(self, query, passages):
        self.calls.append((query, list(passages)))
        return [self.scores[p] for p in passages]


@pytest.fixture
def backends(monkeypatch):
    env = SimpleNamespace(dense=[], bm25=[], dense_calls=[], chunk_calls=[], bm25_calls=[])

    def fake_dense(client, embedder, scenario, query, top_k, doc_type, chunking, collection):
        env.dense_calls.append((query, top_k, doc_type, collection))
        return env.dense[:top_k]

    def fake_chunks(client, embedder, scenario, chunking, collection):
        env.chunk_calls.append((scenario.name, collection))
        return ["all chunks"]

    def fake_bm25(chunks, query, limit, doc_type):
        env.bm25_calls.append((chunks, query, limit, doc_type))
        return env.bm25[:limit]

    monkeypatch.setattr(search, "search_documents", fake_dense)
    monkeypatch.setattr(search, "load_chunks", fake_chunks)
    monkeypatch.setattr(search, "bm25_search", fake_bm25)
    return env


SCENARIO = SimpleNamespace(name="s1")


def run(mode="hybrid", **kw):
    args = dict(top_k=3, candidates=5) | kw
    return retrieve("client", FakeEmbedder(), SCENARIO, "where is NW-118", mode, **args)


def test_dense_mode_keeps_dense_order_and_scores(backends):
    backends.dense = [hit("D1", 0.9), hit("D2", 0.8), hit("D3", 0.7), hit("D4", 0.6)]
    r = run("dense", doc_type="memo", top_k=2, candidates=4)
    assert backends.dense_calls == [("where is NW-118", 4, "memo", "ledgerwizard_documents")]
    assert backends.chunk_calls == [] and backends.bm25_calls == []
    assert [(h.rank, h.hit.doc_id, h.score, h.dense_rank, h.dense_score, h.bm25_rank, h.rrf_score) for h in r.hits] == [
        (1, "D1", 0.9, 1, 0.9, None, None),
        (2, "D2", 0.8, 2, 0.8, None, None),
    ]
    assert (r.mode, r.reranked, r.candidates) == ("dense", False, 4)
    assert set(r.timings_ms) == {"dense", "retrieval", "total"}


def test_bm25_mode_never_embeds_the_query(backends):
    class NoQueryEmbedding(FakeEmbedder):
        def embed_query(self, query):
            raise AssertionError("BM25 must not embed the query")

    backends.bm25 = [hit("D3", 2.5), hit("D1", 1.1)]
    r = retrieve("client", NoQueryEmbedding(), SCENARIO, "NW-118", "bm25", top_k=5, candidates=5, doc_type="x")
    assert backends.dense_calls == [] and backends.chunk_calls == [("s1", "ledgerwizard_documents")]
    assert backends.bm25_calls == [(["all chunks"], "NW-118", 5, "x")]
    assert [(h.hit.doc_id, h.score, h.bm25_rank, h.bm25_score, h.dense_rank) for h in r.hits] == [
        ("D3", 2.5, 1, 2.5, None),
        ("D1", 1.1, 2, 1.1, None),
    ]
    assert set(r.timings_ms) == {"bm25", "retrieval", "total"}


def test_hybrid_fuses_ranks_deduplicates_chunks_and_keeps_components(backends):
    backends.dense = [hit("D1", 0.9), hit("D2", 0.8), hit("D3", 0.7)]
    backends.bm25 = [hit("D3", 4.0), hit("D9", 2.0), hit("D1", 1.0)]
    r = run(rrf_k=60)
    assert [h.hit.doc_id for h in r.hits] == ["D1", "D3", "D2"]  # D1 and D3 are found by both retrievers
    first = r.hits[0]
    assert (first.dense_rank, first.dense_score, first.bm25_rank, first.bm25_score) == (1, 0.9, 3, 1.0)
    assert first.rrf_score == pytest.approx(1 / 61 + 1 / 63) and first.score == first.rrf_score
    assert r.candidates == 4  # D1, D2, D3, D9: each chunk once
    assert set(r.timings_ms) == {"dense", "bm25", "retrieval", "total"}
    assert len({h.hit.chunk_id for h in r.hits}) == len(r.hits)


def test_hybrid_ties_prefer_the_better_component_rank(backends):
    backends.dense = [hit("D2", 0.9), hit("D5", 0.5)]
    backends.bm25 = [hit("D1", 3.0)]
    r = run(top_k=3)
    assert [h.hit.doc_id for h in r.hits] == ["D1", "D2", "D5"]  # D1 and D2 both have 1/61; doc id breaks the tie
    assert r.hits[0].rrf_score == r.hits[1].rrf_score


def test_hybrid_candidate_set_is_truncated_to_the_candidate_depth(backends):
    backends.dense = [hit(f"A{i}", 1 - i / 10) for i in range(5)]
    backends.bm25 = [hit(f"B{i}", 5 - i) for i in range(5)]
    r = run(top_k=2, candidates=5)
    assert r.candidates == 5 and len(r.hits) == 2


def test_hybrid_keeps_dense_results_when_the_query_has_no_lexical_terms(backends, monkeypatch):
    """Regression: a stop-word-only query made hybrid fail although dense retrieval had results."""
    from ledger_wizard.retrieval.lexical import NoSearchableTermsError

    def no_terms(chunks, query, limit, doc_type):
        raise NoSearchableTermsError("query has no searchable terms")

    monkeypatch.setattr(search, "bm25_search", no_terms)
    backends.dense = [hit("D1", 0.9), hit("D2", 0.8)]
    r = run("hybrid")
    assert [h.hit.doc_id for h in r.hits] == ["D1", "D2"]
    assert all(h.dense_rank and h.bm25_rank is None for h in r.hits)
    assert r.notes and r.notes[0].startswith("BM25 skipped: the query has no searchable terms")
    assert "bm25" in r.timings_ms  # the chunk load and freshness check still ran


def test_bm25_mode_still_reports_a_query_without_terms(backends, monkeypatch):
    from ledger_wizard.retrieval.lexical import NoSearchableTermsError

    def no_terms(chunks, query, limit, doc_type):
        raise NoSearchableTermsError("query has no searchable terms")

    monkeypatch.setattr(search, "bm25_search", no_terms)
    with pytest.raises(NoSearchableTermsError):
        run("bm25")


def test_hybrid_does_not_hide_genuine_bm25_failures(backends, monkeypatch):
    def broken(chunks, query, limit, doc_type):
        raise ValueError("corrupt chunk payload")

    monkeypatch.setattr(search, "bm25_search", broken)
    backends.dense = [hit("D1", 0.9)]
    with pytest.raises(ValueError, match="corrupt chunk payload"):
        run("hybrid")


def test_successful_retrieval_has_no_notes(backends):
    backends.dense = [hit("D1", 0.9)]
    backends.bm25 = [hit("D1", 1.0)]
    assert run("hybrid").notes == []


def test_reranking_reorders_the_candidate_set_before_top_k(backends):
    backends.dense = [hit("D1", 0.9, text="p1"), hit("D2", 0.8, text="p2"), hit("D3", 0.7, text="p3")]
    reranker = FakeReranker({"p1": -2.0, "p2": 3.0, "p3": 3.0})
    r = run("dense", top_k=2, candidates=3, reranker=reranker)
    assert reranker.calls == [("where is NW-118", ["p1", "p2", "p3"])]  # every candidate, not just the top-k
    assert [(h.rank, h.hit.doc_id, h.score, h.rerank_score, h.dense_rank) for h in r.hits] == [
        (1, "D2", 3.0, 3.0, 2),
        (2, "D3", 3.0, 3.0, 3),
    ]  # tie keeps the retrieval order
    assert r.reranked and "rerank" in r.timings_ms


def test_no_candidates_means_no_reranker_call(backends):
    reranker = FakeReranker({})
    r = run("bm25", reranker=reranker)
    assert r.hits == [] and r.candidates == 0 and reranker.calls == [] and r.reranked
    assert "rerank" not in r.timings_ms


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"mode": "sparse"}, "mode must be one of dense, bm25, hybrid"),
        ({"top_k": 0}, "top_k <= candidates"),
        ({"top_k": 6, "candidates": 5}, "top_k <= candidates"),
        ({"candidates": 51}, "candidates <= 50"),
        ({"query": "   "}, "query is empty"),
    ],
)
def test_invalid_requests_are_rejected_before_any_search(backends, kwargs, message):
    args = {"mode": "hybrid", "query": "q", "top_k": 3, "candidates": 5} | kwargs
    with pytest.raises(ValueError, match=message):
        retrieve("client", FakeEmbedder(), SCENARIO, args.pop("query"), args.pop("mode"), **args)
    assert backends.dense_calls == [] and backends.chunk_calls == []


def test_ranked_hit_defaults():
    h = RankedHit(hit=hit("D1", 0.5), rank=1, score=0.5)
    assert (h.dense_rank, h.bm25_rank, h.rrf_score, h.rerank_score) == (None, None, None, None)


# ------------------------------------------------------------------------ reranker


def pair_tokenizer() -> Tokenizer:
    vocab = {w: i for i, w in enumerate(["[UNK]", "[CLS]", "[SEP]", "invoice", "bank", "payment"])}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    tok.enable_truncation(max_length=5)  # FastEmbed truncates; the wrapper must measure without it
    return tok


class FakeCrossEncoder:
    instances = []

    def __init__(self, model_name, cache_dir=None, providers=None):
        self.args = (model_name, cache_dir, providers)
        self.model = SimpleNamespace(tokenizer=pair_tokenizer())
        self.calls = []
        FakeCrossEncoder.instances.append(self)

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        return iter([float(len(d)) for d in documents])


@pytest.fixture
def cross_encoder(monkeypatch, tmp_path):
    import fastembed.rerank.cross_encoder as module

    monkeypatch.setattr(module, "TextCrossEncoder", FakeCrossEncoder)
    monkeypatch.setattr(rerank.CrossEncoderReranker, "max_tokens", 8)
    return rerank.CrossEncoderReranker(cache_dir=tmp_path), FakeCrossEncoder.instances[-1]


def test_reranker_loads_the_selected_model_on_cpu(cross_encoder, tmp_path):
    r, model = cross_encoder
    assert model.args == ("Xenova/ms-marco-MiniLM-L-6-v2", str(tmp_path), ["CPUExecutionProvider"])
    assert r.model_name == rerank.RERANK_MODEL and rerank.RERANK_UPSTREAM == "cross-encoder/ms-marco-MiniLM-L6-v2"


def test_reranker_default_cache_dir(monkeypatch, tmp_path):
    import fastembed.rerank.cross_encoder as module

    monkeypatch.setattr(module, "TextCrossEncoder", FakeCrossEncoder)
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", str(tmp_path / "models"))
    rerank.CrossEncoderReranker()
    assert FakeCrossEncoder.instances[-1].args[1] == str(tmp_path / "models")


def test_reranker_scores_pairs_in_input_order(cross_encoder):
    r, model = cross_encoder
    assert r.score("invoice", ["bank", "bank payment"]) == [4.0, 12.0]
    assert model.calls == [("invoice", ["bank", "bank payment"])]


def test_reranker_measures_pairs_without_truncation_and_refuses_long_ones(cross_encoder):
    r, model = cross_encoder
    assert r.pair_tokens("invoice", "bank payment bank") == 7  # [CLS] q [SEP] p p p [SEP], beyond truncation at 5
    with pytest.raises(ValueError, match="9 tokens, above the reranker's 8-token limit"):
        r.score("invoice", ["bank", "bank payment bank payment bank"])
    assert model.calls == []  # nothing is scored when any pair is too long


def test_is_reranker_cached(tmp_path):
    assert not rerank.is_reranker_cached(tmp_path)
    snap = tmp_path / "models--Xenova--ms-marco-MiniLM-L-6-v2" / "snapshots" / "abc" / "onnx"
    snap.mkdir(parents=True)
    assert not rerank.is_reranker_cached(tmp_path)
    (snap / "model.onnx").write_bytes(b"onnx")
    assert rerank.is_reranker_cached(tmp_path)


def test_is_reranker_cached_uses_default_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", str(tmp_path))
    assert rerank.is_reranker_cached() is False


# ------------------------------------------------------------------ retrieval preflight (review 10.3 F5)


@pytest.mark.parametrize(
    "mode, top_k, candidates, rrf_k, message",
    [
        ("semantic", 5, 20, 60, "mode must be one of"),
        ("hybrid", 0, 20, 60, "require 1 <= top_k"),
        ("hybrid", 6, 5, 60, "require 1 <= top_k"),
        ("hybrid", 5, 500, 60, "require 1 <= top_k"),
        ("hybrid", 5, 20, 0, "RRF constant k must be at least 1"),
    ],
)
def test_invalid_retrieval_settings_are_rejected_before_any_search(mode, top_k, candidates, rrf_k, message):
    with pytest.raises(ValueError, match=message):
        search.validate_settings(mode, top_k, candidates, rrf_k)
    search.validate_settings("dense", 5, 20, 0)  # the RRF constant only matters for hybrid


def test_preflight_checks_the_index_without_running_a_query(monkeypatch):
    checked = []
    embedder = SimpleNamespace(embed_query=lambda q: pytest.fail("preflight must not embed or search"))
    monkeypatch.setattr(search, "require_current_index", lambda *a: checked.append(a))
    search.preflight("qdrant", embedder, "scenario", "hybrid", 5, 20, 60, "chunking", "col")
    assert checked == [("qdrant", embedder, "scenario", "chunking", "col")]

    monkeypatch.setattr(search, "require_current_index", lambda *a: (_ for _ in ()).throw(LookupError("not indexed")))
    with pytest.raises(LookupError, match="not indexed"):
        search.preflight("qdrant", embedder, "scenario")
