"""Unit tests: retrieval embedding wrapper, chunking, Qdrant store logic (client mocked) and CLI.

No model download, no server, no network: FastEmbed's model class and the Qdrant client are
replaced at their boundaries; the BGE wrapper is exercised with a tiny real `tokenizers` model.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import fastembed
import numpy as np
import pytest
from conftest import FakeEmbedder
from qdrant_client import models
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from ledger_wizard.domain import SourceDocument
from ledger_wizard.ingestion import Scenario
from ledger_wizard.retrieval import cli, embedding, store
from ledger_wizard.retrieval.chunking import Chunk, ChunkingConfig, chunk_text
from ledger_wizard.retrieval.embedding import QUERY_INSTRUCTION, validate_vector, with_query_instruction

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------- embedding


def test_validate_vector_accepts_and_converts():
    assert validate_vector(np.array([0.5, -0.5], dtype=np.float32), 2) == [0.5, -0.5]


@pytest.mark.parametrize("vector, message", [
    ([1.0], "1 dimensions, expected 2"), ([float("nan"), 1.0], "NaN"), ([float("inf"), 1.0], "NaN"),
    ([0.0, 0.0], "zero vector")])
def test_validate_vector_rejects(vector, message):
    with pytest.raises(ValueError, match=message):
        validate_vector(vector, 2)


@pytest.mark.parametrize("query", [
    "  where is the bank payment? ",
    QUERY_INSTRUCTION + "where is the bank payment?",
    QUERY_INSTRUCTION.strip() + "   where is the bank payment?",
])
def test_query_instruction_added_exactly_once(query):
    assert with_query_instruction(query) == QUERY_INSTRUCTION + "where is the bank payment?"


@pytest.mark.parametrize("query", ["", "   ", QUERY_INSTRUCTION])
def test_empty_query_rejected(query):
    with pytest.raises(ValueError, match="empty"):
        with_query_instruction(query)


def test_default_cache_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("LEDGERWIZARD_MODEL_CACHE", raising=False)
    assert embedding.default_cache_dir().parts[-3:] == (".ledgerwizard", "models", "fastembed")
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", str(tmp_path))
    assert embedding.default_cache_dir() == tmp_path


def tiny_tokenizer() -> Tokenizer:
    vocab = {w: i for i, w in enumerate(["[UNK]", "[CLS]", "[SEP]", "invoice", "bank", "payment", "represent"])}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tok.enable_truncation(max_length=4)  # like FastEmbed's silent truncation, but tiny
    return tok


class FakeTextEmbedding:
    instances = []

    def __init__(self, model_name, cache_dir=None, providers=None):
        self.args = (model_name, cache_dir, providers)
        self.model = SimpleNamespace(tokenizer=tiny_tokenizer())
        self.queries = []
        self.vector = np.array([0.6, 0.8], dtype=np.float32)
        FakeTextEmbedding.instances.append(self)

    def passage_embed(self, texts):
        return [self.vector for _ in texts]

    def query_embed(self, texts):
        self.queries.extend(texts)
        return [self.vector for _ in texts]


@pytest.fixture
def bge(monkeypatch, tmp_path):
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setattr(embedding.BgeEmbedder, "dim", 2)
    monkeypatch.setattr(embedding.BgeEmbedder, "max_tokens", 14)
    e = embedding.BgeEmbedder(cache_dir=tmp_path)
    return e, FakeTextEmbedding.instances[-1]


def test_bge_loads_model_from_cache_on_cpu(bge, tmp_path):
    _, model = bge
    assert model.args == ("BAAI/bge-small-en-v1.5", str(tmp_path), ["CPUExecutionProvider"])


def test_bge_default_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", str(tmp_path / "c"))
    embedding.BgeEmbedder()
    assert FakeTextEmbedding.instances[-1].args[1] == str(tmp_path / "c")


def test_bge_counts_tokens_without_truncation(bge):
    e, model = bge
    text = "invoice bank payment invoice bank payment"
    assert e.count_tokens(text) == 8  # 6 words + [CLS] + [SEP], beyond the tokenizer's truncation at 4
    assert len(model.model.tokenizer.encode(text).ids) == 4  # the original still truncates
    assert e.token_spans("invoice  bank") == [(0, 7), (9, 13)]


def test_bge_embeds_passages_without_instruction(bge):
    e, model = bge
    assert e.embed_passages(["invoice", "bank"]) == [pytest.approx([0.6, 0.8])] * 2
    assert model.queries == []
    with pytest.raises(ValueError, match="exceeds the 14-token limit"):
        e.embed_passages(["invoice " * 13])


def test_bge_embeds_query_with_instruction_and_limit(bge):
    e, model = bge
    assert e.embed_query("bank payment") == pytest.approx([0.6, 0.8])
    assert model.queries == [QUERY_INSTRUCTION + "bank payment"]
    with pytest.raises(ValueError, match=r"query of \d+ tokens \(with instruction\) exceeds"):
        e.embed_query("bank " * 5)


def test_bge_rejects_invalid_model_output(bge):
    e, model = bge
    model.vector = np.array([0.0, 0.0])
    with pytest.raises(ValueError, match="zero vector"):
        e.embed_passages(["invoice"])


# ----------------------------------------------------------------------- chunking


@pytest.mark.parametrize("kwargs, message", [
    ({"chunk_size": 0}, "at least 1"), ({"overlap": -1}, "overlap"), ({"chunk_size": 4, "overlap": 4}, "overlap"),
    ({"chunk_size": 511}, "exceeds max_tokens 512")])
def test_chunking_config_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChunkingConfig(**kwargs)


def test_chunking_defaults_and_config_id():
    c = ChunkingConfig()
    assert (c.chunk_size, c.overlap, c.max_tokens) == (256, 32, 512)
    assert c.config_id == "chunk=256/32,max=512,chunker=v1"


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_empty_text_has_no_chunks(text):
    assert chunk_text(text, FakeEmbedder()) == []


def test_short_text_is_one_exact_chunk():
    text = "  Total due:\n EUR 800.00  "
    (c,) = chunk_text(text, FakeEmbedder())
    assert c == Chunk(index=0, start=2, end=24, text="Total due:\n EUR 800.00", token_count=6)
    assert text[c.start:c.end] == c.text


def test_long_text_windows_overlap_and_keep_offsets():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text(text, FakeEmbedder(), ChunkingConfig(chunk_size=4, overlap=1, max_tokens=8))
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert all(text[c.start:c.end] == c.text and c.token_count == 6 for c in chunks)
    assert [c.index for c in chunks] == [0, 1, 2]


def test_last_window_is_not_duplicated():
    text = " ".join(f"w{i}" for i in range(5))
    chunks = chunk_text(text, FakeEmbedder(), ChunkingConfig(chunk_size=4, overlap=2, max_tokens=8))
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w2 w3 w4"]


def test_chunk_over_model_limit_is_rejected():
    class Inflating(FakeEmbedder):
        def count_tokens(self, text):
            return 999

    with pytest.raises(ValueError, match="chunk 0 has 999 tokens"):
        chunk_text("a b c", Inflating())


# --------------------------------------------------------------------------- store


def test_chunk_ids_are_stable_and_scenario_specific():
    assert store.chunk_id("a", "D001", 0) == store.chunk_id("a", "D001", 0)
    assert len({store.chunk_id("a", "D001", 0), store.chunk_id("b", "D001", 0), store.chunk_id("a", "D001", 1)}) == 3


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_scenario_filter_is_mandatory(bad):
    with pytest.raises(ValueError, match="scenario_id is required"):
        store.scenario_filter(bad)


def test_scenario_filter_with_doc_type():
    f = store.scenario_filter("a", "bank_statement")
    assert [(c.key, c.match.value) for c in f.must] == [("scenario_id", "a"), ("doc_type", "bank_statement")]


def mock_client(exists=True, size=16, distance=models.Distance.COSINE, clash=(), indexed=(), page_size=None):
    """Qdrant client double. ``clash`` answers the compatibility scroll (filter with must_not);
    ``indexed`` = (doc_id, doc_sha256) pairs answer the per-scenario freshness scroll, optionally paged."""
    client = MagicMock()
    client.collection_exists.return_value = exists
    client.get_collection.return_value.config.params.vectors = models.VectorParams(size=size, distance=distance)
    points = [SimpleNamespace(payload={"doc_id": d, "doc_sha256": h}) for d, h in indexed]

    def scroll(collection, **kw):
        if kw["scroll_filter"].must_not:
            return list(clash), None
        start = kw.get("offset") or 0
        end = len(points) if page_size is None else start + page_size
        return points[start:end], (end if end < len(points) else None)

    client.scroll.side_effect = scroll
    client.count.return_value = SimpleNamespace(count=7)
    return client


def test_ensure_collection_creates_missing_collection_with_index():
    client = mock_client(exists=False)
    store.ensure_collection(client, FakeEmbedder(), ChunkingConfig())
    client.create_collection.assert_called_once_with(
        store.COLLECTION, vectors_config=models.VectorParams(size=16, distance=models.Distance.COSINE))
    client.create_payload_index.assert_called_once_with(store.COLLECTION, "scenario_id", models.PayloadSchemaType.KEYWORD)
    client.delete_collection.assert_not_called()


def test_ensure_collection_accepts_matching_existing_collection_without_index():
    client = mock_client()
    store.ensure_collection(client, FakeEmbedder(), ChunkingConfig(), collection="c", payload_index=False)
    client.create_collection.assert_not_called()
    client.create_payload_index.assert_not_called()
    flt = client.scroll.call_args.kwargs["scroll_filter"]
    assert flt.must_not[0].match.value == "fake-bge,dim=16,chunk=256/32,max=512,chunker=v1"


@pytest.mark.parametrize("client", [
    mock_client(size=384), mock_client(distance=models.Distance.DOT),
    mock_client(clash=[SimpleNamespace(payload={"index_config": "other"})])])
def test_ensure_collection_rejects_incompatible_collections(client):
    with pytest.raises(store.IncompatibleIndexError):
        store.ensure_collection(client, FakeEmbedder(), ChunkingConfig())
    client.delete_collection.assert_not_called()


def test_ensure_collection_rejects_named_vectors():
    client = mock_client()
    client.get_collection.return_value.config.params.vectors = {"a": models.VectorParams(size=16, distance="Cosine")}
    with pytest.raises(store.IncompatibleIndexError):
        store.ensure_collection(client, FakeEmbedder(), ChunkingConfig())


def scenario(*docs):
    return Scenario(name="s1", title="t", description="", context=_ctx(), documents=list(docs))


def _ctx():
    from conftest import make_context
    return make_context()


def doc(doc_id, text, doc_type="memo"):
    return SourceDocument(doc_id=doc_id, filename=f"{doc_id}.txt", doc_type=doc_type, title=f"T{doc_id}", text=text)


def test_index_scenario_writes_whitelisted_payload_and_removes_stale(monkeypatch):
    client = mock_client()
    e = FakeEmbedder()
    report = store.index_scenario(client, e, scenario(doc("D1", "alpha beta gamma"), doc("D2", "   ")),
                                  ChunkingConfig(chunk_size=2, overlap=0, max_tokens=8), collection="c")
    (upsert,) = client.upsert.call_args_list
    points = upsert.kwargs["points"]
    assert [p.id for p in points] == [store.chunk_id("s1", "D1", 0), store.chunk_id("s1", "D1", 1)]
    assert set(points[0].payload) == set(store.PAYLOAD_FIELDS)
    assert {"scenario_id": "s1", "doc_id": "D1", "doc_type": "memo", "chunk_index": 1, "chunk_count": 2,
            "char_start": 11, "char_end": 16, "text": "gamma", "token_count": 3, "source": "D1.txt",
            "title": "TD1"}.items() <= points[1].payload.items()
    stale, gone = [c.kwargs["points_selector"].filter for c in client.delete.call_args_list]
    assert [c.key for c in stale.must] == ["scenario_id", "doc_id"] and stale.must_not[0].has_id == [p.id for p in points]
    assert gone.must[0].match.value == "s1" and gone.must_not[0].match.any == ["D1"]
    assert (report.documents, report.chunks, report.skipped_empty, report.points_before, report.points_after) == (
        1, 2, ["D2"], 7, 7)
    assert report.scenario_id == "s1" and report.seconds >= 0


def test_index_scenario_without_content_clears_the_scenario():
    client = mock_client()
    report = store.index_scenario(client, FakeEmbedder(), scenario(doc("D1", "")), payload_index=False)
    client.upsert.assert_not_called()
    (gone,) = [c.kwargs["points_selector"].filter for c in client.delete.call_args_list]
    assert gone.must_not == [] and gone.must[0].match.value == "s1"
    assert report.documents == 0 and report.skipped_empty == ["D1"]


def test_index_scenario_embeds_everything_before_writing():
    class Failing(FakeEmbedder):
        def embed_passages(self, texts):
            if "second" in texts[0]:
                raise RuntimeError("model failed")
            return super().embed_passages(texts)

    client = mock_client()
    with pytest.raises(RuntimeError, match="model failed"):
        store.index_scenario(client, Failing(), scenario(doc("D1", "first doc"), doc("D2", "second doc")))
    client.upsert.assert_not_called()
    client.delete.assert_not_called()


ALPHA = "alpha beta"
FRESH = [("D1", store.doc_sha256(ALPHA))]


def hit_payload(**kw):
    return {"scenario_id": "s1", "doc_id": "D1", "doc_type": "memo", "chunk_index": 0, "char_start": 0,
            "char_end": 5, "text": "alpha", "token_count": 3, "doc_sha256": store.doc_sha256(ALPHA)} | kw


def test_search_documents_scopes_and_maps_results():
    client = mock_client(indexed=FRESH)
    client.query_points.return_value = SimpleNamespace(points=[SimpleNamespace(score=0.9, payload=hit_payload())])
    hits = store.search_documents(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), "alpha?", top_k=3,
                                  doc_type="memo")
    assert hits == [store.SearchHit(0.9, "s1", "D1", "memo", 0, 0, 5, "alpha", 3)]
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["limit"] == 3 and [c.match.value for c in kwargs["query_filter"].must] == ["s1", "memo"]
    assert len(kwargs["query"]) == 16


@pytest.mark.parametrize("payload", [hit_payload(scenario_id="s2"), None])
def test_search_documents_rejects_foreign_or_unscoped_points(payload):
    client = mock_client(indexed=FRESH)
    client.query_points.return_value = SimpleNamespace(points=[SimpleNamespace(score=0.9, payload=payload)])
    with pytest.raises(RuntimeError, match="scenario isolation violated"):
        store.search_documents(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), "alpha")


def test_search_documents_rejects_hit_from_an_older_document_version():
    """Defence in depth: even if the status check passed, a hit whose hash differs is refused."""
    client = mock_client(indexed=FRESH)
    client.query_points.return_value = SimpleNamespace(points=[SimpleNamespace(
        score=0.9, payload=hit_payload(doc_sha256="old"))])
    with pytest.raises(store.StaleIndexError, match="D1 changed since indexing"):
        store.search_documents(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), "alpha")


@pytest.mark.parametrize("client, error, message", [
    (mock_client(exists=False), LookupError, "is not indexed"),
    (mock_client(), LookupError, "is not indexed"),
    (mock_client(size=384, indexed=FRESH), store.IncompatibleIndexError, "expected 16-dim cosine"),
    (mock_client(clash=[SimpleNamespace(payload={"index_config": "other-model,dim=16"})], indexed=FRESH),
     store.IncompatibleIndexError, "other-model"),
    (mock_client(indexed=[("D1", "old-hash")]), store.StaleIndexError, "changed: D1"),
])
def test_search_documents_enforces_index_state_before_querying(client, error, message):
    with pytest.raises(error, match=message):
        store.search_documents(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), "alpha")
    client.query_points.assert_not_called()


@pytest.mark.parametrize("top_k", [0, store.MAX_TOP_K + 1])
def test_search_documents_validates_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        store.search_documents(mock_client(indexed=FRESH), FakeEmbedder(), scenario(doc("D1", ALPHA)), "a",
                               top_k=top_k)


def test_search_documents_requires_scenario():
    client = mock_client()
    nameless = scenario(doc("D1", ALPHA)).model_copy(update={"name": " "})
    with pytest.raises(ValueError, match="scenario_id is required"):
        store.search_documents(client, FakeEmbedder(), nameless, "alpha")
    client.query_points.assert_not_called()


# ----------------------------------------------------------------------------- CLI


def test_connect_uses_env_url(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "QdrantClient", lambda **kw: seen.update(kw) or "client")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    assert cli.connect() == "client" and seen == {"url": "http://127.0.0.1:6333", "timeout": 30}
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:7000")
    cli.connect()
    assert seen["url"] == "http://127.0.0.1:7000"


def test_load_embedder_builds_bge(monkeypatch):
    monkeypatch.setattr(cli, "BgeEmbedder", lambda: "bge")
    assert cli.load_embedder() == "bge"


@pytest.fixture
def cli_env(monkeypatch):
    calls = SimpleNamespace(indexed=[], searched=[])
    monkeypatch.setattr(cli, "connect", lambda: "client")
    monkeypatch.setattr(cli, "load_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(cli, "list_scenarios", lambda: ["a", "b"])
    monkeypatch.setattr(cli, "load_scenario", lambda name: SimpleNamespace(name=name))

    def fake_index(client, e, sc):
        calls.indexed.append(sc.name)
        return store.IndexReport(sc.name, 2, 3, ["D9"] if sc.name == "b" else [], 0, 3, 0.5)

    def fake_search(client, e, sc, query, top_k, doc_type):
        calls.searched.append((sc.name, query, top_k, doc_type))
        return [store.SearchHit(0.87654, sc.name, "D2", "memo", 1, 10, 30, "line one\n  line two", 7)]

    monkeypatch.setattr(cli, "index_scenario", fake_index)
    monkeypatch.setattr(cli, "search_documents", fake_search)
    return calls


def test_cli_index_all_and_selected(cli_env, capsys):
    assert cli.main(["index"]) == 0
    out = capsys.readouterr().out
    assert cli_env.indexed == ["a", "b"]
    assert "fake-bge (16 dims), collection ledgerwizard_documents" in out
    assert "a: 2 docs, 3 chunks, points 0 -> 3, 0.50s\n" in out and "skipped empty: ['D9']" in out
    cli.main(["index", "b"])
    assert cli_env.indexed[-1] == "b"


def test_cli_search(cli_env, capsys):
    assert cli.main(["search", "a", "bank payment", "--top-k", "2", "--doc-type", "memo"]) == 0
    assert cli_env.searched == [("a", "bank payment", 2, "memo")]
    out = capsys.readouterr().out
    assert "1 hit(s) in" in out and "1. 0.8765 D2 [memo] chunk 1 chars 10-30: line one line two" in out


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        cli.main([])


# ------------------------------------------------------- status, model cache, examples


def test_is_model_cached(tmp_path):
    assert not embedding.is_model_cached(tmp_path)
    snap = tmp_path / "models--Qdrant--bge-small-en-v1.5-onnx-Q" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    assert not embedding.is_model_cached(tmp_path)  # snapshot without the ONNX file
    (snap / "model_optimized.onnx").write_bytes(b"onnx")
    assert embedding.is_model_cached(tmp_path)


def test_is_model_cached_uses_default_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LEDGERWIZARD_MODEL_CACHE", str(tmp_path))
    assert embedding.is_model_cached() is False


def test_index_status_never_creates_or_changes_anything():
    client = mock_client(exists=False)
    status = store.index_status(client, FakeEmbedder(), scenario(doc("D1", ALPHA)))
    assert status == store.IndexStatus("no_collection", 0, "collection 'ledgerwizard_documents' does not exist yet")
    client.create_collection.assert_not_called()


def test_index_status_reports_incompatible_collection():
    client = mock_client(size=384, indexed=FRESH)
    status = store.index_status(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), collection="c")
    assert status.state == "incompatible" and "expected 16-dim cosine" in status.detail


def test_index_status_fresh_and_unindexed():
    sc = scenario(doc("D1", ALPHA), doc("D2", "  "))  # whitespace-only D2 is never indexed: not "added"
    assert store.index_status(mock_client(indexed=FRESH * 2), FakeEmbedder(), sc) == store.IndexStatus("indexed", 2)
    assert store.index_status(mock_client(), FakeEmbedder(), sc) == store.IndexStatus("not_indexed", 0)


@pytest.mark.parametrize("docs, detail", [
    ([doc("D1", "alpha beta CHANGED")], "changed: D1"),
    ([doc("D1", ALPHA), doc("D3", "new doc")], "added: D3"),
    ([], "removed or empty: D1"),
    ([doc("D1", "   ")], "removed or empty: D1"),  # document became empty
])
def test_index_status_detects_stale_content(docs, detail):
    status = store.index_status(mock_client(indexed=FRESH), FakeEmbedder(), scenario(*docs))
    assert status == store.IndexStatus("stale", 1, detail)


def test_index_status_lists_all_changes_and_reads_every_page():
    indexed = [("D1", "old"), ("D2", store.doc_sha256("two")), ("D9", "x"), ("D2", store.doc_sha256("two"))]
    client = mock_client(indexed=indexed, page_size=1)
    status = store.index_status(client, FakeEmbedder(), scenario(doc("D1", "one"), doc("D2", "two"), doc("D4", "four")))
    assert status == store.IndexStatus("stale", 4, "changed: D1; added: D4; removed or empty: D9")
    assert client.scroll.call_count == 1 + 4  # compatibility check + one call per page
    assert all(c.kwargs["with_vectors"] is False for c in client.scroll.call_args_list[1:])


def test_index_status_flags_mixed_versions_of_one_document():
    client = mock_client(indexed=FRESH + [("D1", "old")])  # chunks from two versions of D1
    assert store.index_status(client, FakeEmbedder(), scenario(doc("D1", ALPHA))).state == "stale"


def test_index_status_accepts_unloaded_bge_class():
    """The UI asks for status before loading the model: class attributes are enough."""
    client = mock_client(size=384, indexed=FRESH)
    assert store.index_status(client, embedding.BgeEmbedder, scenario(doc("D1", ALPHA))).state == "indexed"
    flt = client.scroll.call_args_list[0].kwargs["scroll_filter"]
    assert flt.must_not[0].match.value == "BAAI/bge-small-en-v1.5,dim=384,chunk=256/32,max=512,chunker=v1"


def test_explicit_chunking_must_match_the_index():
    client = mock_client(clash=[SimpleNamespace(payload={"index_config": "fake-bge,dim=16,chunk=256/32"})],
                         indexed=FRESH)
    status = store.index_status(client, FakeEmbedder(), scenario(doc("D1", ALPHA)), ChunkingConfig(chunk_size=128))
    assert status.state == "incompatible"
    assert "chunk=128/32" in client.scroll.call_args_list[0].kwargs["scroll_filter"].must_not[0].match.value


def test_examples_cover_every_scenario_and_keep_the_known_miss():
    from ledger_wizard.retrieval.examples import EXAMPLES, examples_for, expected_rank

    assert {e.scenario_id for e in EXAMPLES} == {"a_normal", "b_duplicate", "c_inconsistent", "fb_cov_hea_m1_0060",
                                                 "fb_cov_pro_m1_0075", "fb_cov_pro_q1_0080"}
    miss = [e for e in examples_for("a_normal") if e.note]
    assert len(miss) == 1 and miss[0].expected_doc_id == "D004" and "BM25" in miss[0].note
    assert examples_for("nope") == []
    assert expected_rank("D4", ["D2", "D4", "D4"]) == 2 and expected_rank("D9", ["D1"]) is None
