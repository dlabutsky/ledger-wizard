# Vector search: environment and retrieval layer

> This guide is written for Windows. On Linux/macOS the same files live in `~/.ledgerwizard`.

Checkpoints 5.1 (environment), 5.2 (retrieval layer) and 7 (BM25, hybrid search, reranking). Windows 11,
Python 3.14, uv, CPU only. No Docker, WSL, PyTorch or CUDA.

## Installed versions (verified 2026-11-29)

| Component | Version | Source |
|---|---|---|
| fastembed | 0.9.1 | PyPI (pure Python wheel) |
| onnxruntime | 1.32.0 | PyPI `cp314-win_amd64` wheel; uses `CPUExecutionProvider` |
| qdrant-client | 1.20.0 | PyPI |
| tokenizers | 0.23.3 | PyPI (FastEmbed dependency) |
| rank-bm25 (Checkpoint 7) | 0.2.2 | PyPI (pure Python wheel, Apache-2.0, depends only on numpy) |
| Reranking model (Checkpoint 7) | `cross-encoder/ms-marco-MiniLM-L6-v2`, Apache-2.0, English | FastEmbed's source `Xenova/ms-marco-MiniLM-L-6-v2`, file `onnx/model.onnx` (91 MB, fp32 ONNX); max 512 tokens per query + passage |
| Embedding model | `BAAI/bge-small-en-v1.5`, 384 dims, MIT | FastEmbed's official source for this model: Hugging Face `Qdrant/bge-small-en-v1.5-onnx-Q`, snapshot `aa8f8b06…`, file `model_optimized.onnx` (quantized, about 65 MB) |
| Qdrant server | 1.20.2 (build `23065a0b`) | GitHub release `qdrant-x86_64-pc-windows-msvc.zip`, sha256 `7a5290b9…2718b32` (matches GitHub's published digest) |
| Qdrant Web UI | v0.2.21 | GitHub `qdrant-web-ui` release `dist-qdrant.zip`, sha256 `04394a5e…88a63` (matches GitHub's published digest) |

The Windows server zip contains only `qdrant.exe`. The dashboard was installed the way Qdrant's `tools/sync-web-ui.sh` does it: the latest UI release, plus `openapi.json` from the server's v1.20.2 tag.

## Runtime files (outside Git)

Everything lives under `%USERPROFILE%\.ledgerwizard\`:

```
models\fastembed\          FastEmbed / Hugging Face model cache  (override: LEDGERWIZARD_MODEL_CACHE)
qdrant\v1.20.2\qdrant.exe  server binary
qdrant\v1.20.2\static\     Web UI assets + openapi.json
qdrant\config.yaml         copy of deploy/qdrant/config.yaml (relative paths)
qdrant\storage\            persistent collections
qdrant\snapshots\          snapshots
```

**Why not `%LOCALAPPDATA%`:** Claude Desktop runs as a packaged Windows app, so files it writes under `%LOCALAPPDATA%` are redirected into the app's private `Packages\Claude_…\LocalCache` folder. PyCharm and normal terminals can't see them there. `%USERPROFILE%` is not redirected.

## Starting Qdrant (independently of Claude Code)

The repository holds the configuration template, `deploy/qdrant/config.yaml`:
- binds to `127.0.0.1` only, with REST on 6333 and gRPC on 6334
- telemetry off
- storage, snapshots and Web UI paths are relative to the working directory, so there are no user-specific paths

One-time setup:
1. Put the official `qdrant.exe` in `%USERPROFILE%\.ledgerwizard\qdrant\v1.20.2\`.
2. Unpack the Web UI `dist\` folder into `v1.20.2\static\` and add `openapi.json`.
3. Copy the template:

```powershell
Copy-Item deploy\qdrant\config.yaml $env:USERPROFILE\.ledgerwizard\qdrant\config.yaml
```

Start the server in any PowerShell window. It needs no Claude Code, PyCharm or Python:

```powershell
cd $env:USERPROFILE\.ledgerwizard\qdrant
.\v1.20.2\qdrant.exe --config-path config.yaml
```

Always start it from that folder:
- the relative paths resolve against the working directory
- Qdrant writes a `.qdrant-initialized` marker there

Endpoints:
- REST: http://127.0.0.1:6333
- Health check: http://127.0.0.1:6333/healthz
- Dashboard: http://localhost:6333/dashboard

Stop the server with Ctrl+C.

Expected startup warnings that are harmless:
- `Config file not found: config/config` (the built-in defaults are used)
- `Filesystem type check is not supported on this platform`

**Note on the current machine:** its `config.yaml` was written in 5.1 with absolute paths to the same folders. It behaves identically to the template, and replacing it with the template is optional.

## Retrieval layer (`ledger_wizard/retrieval/`)

| Module | Responsibility |
|---|---|
| `embedding.py` | `BgeEmbedder`, one reused FastEmbed instance (described below) |
| `chunking.py` | token-aware windows over the original text: default 256 tokens with 32 overlap and a 512-token limit. Every chunk is exactly `text[start:end]` and is re-measured against the limit. Empty documents give no chunks, and invalid parameters raise. |
| `store.py` | the collection `ledgerwizard_documents`, plus indexing and search (described below) |
| `cli.py` | `ledger-wizard-retrieval index [SCENARIO...]` and `ledger-wizard-retrieval search SCENARIO "query" [--top-k N] [--doc-type T]` |

**`BgeEmbedder` (`embedding.py`):**
- Documents use `passage_embed` with no prefix.
- Queries use `query_embed` with the BGE instruction "Represent this sentence for searching relevant passages: ". The instruction is added exactly once, even if the query already starts with it.
- Token counts come from a copy of the model's tokenizer with truncation turned off, so nothing is silently cut at 512 tokens. Oversized passages and queries raise an error.
- Vectors must be 384-dim, finite and non-zero.

**Collection and indexing (`store.py`):**
- The collection `ledgerwizard_documents` uses 384-dim cosine vectors and has a keyword payload index on `scenario_id` (server mode).
- An existing collection is validated before use: its vector size, its distance, and an `index_config` stamp (model, dimensions, chunking). Incompatible data raises an error instead of being mixed, and collections are never deleted automatically.
- Point IDs are `uuid5(scenario_id/doc_id/chunk_index)`. Re-indexing therefore overwrites the same points, and repeated document IDs in different scenarios never collide.
- `index_scenario` embeds every chunk before it writes or deletes anything. It then upserts, removes stale chunks of changed documents, and removes documents that disappeared or became empty.
- The payload is a fixed whitelist:
  - `scenario_id`, `doc_id`, `doc_type`, `title`, `source`
  - `chunk_index`, `chunk_count`, `char_start`, `char_end`, `token_count`
  - `text`, `doc_sha256`, `index_config`

  It only ever reads `Scenario.documents`, so FinBalance roles, gold answers and mock responses can't reach it.

**Search (`search_documents`):**
- Takes the `Scenario` object, so it always knows that scenario's current documents.
- **Scenario scope:** the `scenario_id` filter is always applied, and any result from another scenario raises.
- **Checks before querying:** search refuses to run unless the index is compatible and fresh:
  - **Compatible:** vector size, cosine distance, and an `index_config` stamp with model, dimensions and chunking. Non-default chunking must be passed explicitly and must match what was indexed.
  - **Fresh:** `index_status` compares each document's stored `doc_sha256` with the current text, so changed, added, removed and emptied documents are detected.

  The errors are `IncompatibleIndexError`, `StaleIndexError`, or `LookupError` if the scenario isn't indexed. Every returned hit's hash is re-checked against the current document.
- `top_k` defaults to 5 and must be between 1 and 50. A `doc_type` filter is optional.
- Each result carries its real cosine score, the chunk text, the document ID, the source character offsets and the token count.
- The CLI and the Streamlit tab both go through this function, so they cannot skip the checks.

This is standalone retrieval, not RAG: nothing generates an answer from the retrieved chunks.

**BM25, hybrid search and reranking (Checkpoint 7):**
- `store.load_chunks` returns every indexed chunk of one scenario. It runs the same scope, compatibility and
  freshness checks as `search_documents` (both call `require_current_index`) and re-checks each chunk's hash.
- `lexical.bm25_search` ranks those chunks with `rank-bm25` (Okapi scoring, Lucene IDF, k1 = 1.2, b = 0.75)
  and the accounting tokenizer described in [RETRIEVAL.md](RETRIEVAL.md). The document-type filter is applied after scoring, so it
  never changes a score. Chunks sharing no term with the query are not returned.
- `search.retrieve(client, embedder, scenario, query, mode, top_k, candidates, doc_type, reranker, rrf_k)` is the
  single entry point for `dense`, `bm25` and `hybrid`. Hybrid fuses the two rankings with Reciprocal Rank Fusion
  and deduplicates by chunk id (`SearchHit.chunk_id` = the Qdrant point id). An optional reranker rescores the
  candidate set before the final top-k is cut. Each `RankedHit` keeps its dense rank and cosine, BM25 rank and
  score, RRF score and rerank logit; `RetrievalResult.timings_ms` has `dense`, `bm25`, `retrieval`, `rerank`
  and `total`.
- BM25 mode embeds nothing: it only needs the embedding model's name and dimension for the index checks, so it
  works before the model is downloaded.
- `rerank.CrossEncoderReranker` wraps FastEmbed's `TextCrossEncoder` for `Xenova/ms-marco-MiniLM-L-6-v2`
  (ONNX export of `cross-encoder/ms-marco-MiniLM-L6-v2`; Apache-2.0; English; 512-token pairs; ~91 MB; verified
  on Hugging Face 2026-12-01). Like the embedder, it measures each query + passage pair with an untruncated copy
  of the tokenizer and refuses pairs above 512 tokens instead of silently truncating. It is cached in the same
  folder as the embedding model (`models--Xenova--ms-marco-MiniLM-L-6-v2`, 88 MB on disk).

Configuration: `QDRANT_URL` (default `http://127.0.0.1:6333`) and `LEDGERWIZARD_MODEL_CACHE`.

```powershell
uv run ledger-wizard-retrieval index
```
```powershell
uv run ledger-wizard-retrieval search fb_cov_pro_q1_0080 "reminder about record keeping before archiving"
```
```powershell
uv run ledger-wizard-retrieval search a_normal "SI-0042 partial payment" --mode hybrid --rerank
```
```powershell
uv run ledger-wizard-retrieval eval
```

`eval` indexes the scenarios into an in-memory Qdrant by default, so it is reproducible and never touches the
server's collections; `--server` uses the running server and `--json PATH` saves the raw results. The results
are in [RETRIEVAL.md](RETRIEVAL.md).

## Verification results (5.2, real model and real server)

**Indexing:** the six scenarios gave 29 chunks, one per document. The documents are 68–242 tokens, which is below the 256-token chunk size.
- Per-scenario indexing takes 0.19–0.45 s.
- Re-indexing left 29 points (no duplicates).
- The collection has 384-dim cosine vectors and a keyword index on `scenario_id`.

**Paraphrased queries:**

| Scenario | Query | Expected | Rank | Top score |
|---|---|---|---|---|
| a_normal | price offer for office furniture that is not a bill | D005 quote | 1 | 0.645 |
| a_normal | monthly charge for computer maintenance from the IT vendor | D001 | 1 | 0.657 |
| a_normal | How much did the customer pay towards the consulting bill, and what is still outstanding? | D004 remittance | **3** (D002 invoice ranked 1st at 0.608) | 0.569 |
| b_duplicate | confirmation that the bank carried out the transfer to the consultant | D002 | 1 | 0.597 |
| c_inconsistent | supplier says the payment covered the whole bill | D002 | 1 | 0.656 |
| fb_cov_hea_m1_0060 | what was billed for the visit of Marcus Lee | D004 | 1 | 0.638 |
| fb_cov_pro_q1_0080 | reminder about record keeping before the files are archived | D007 memo | 1 | 0.715 |
| fb_cov_pro_m1_0075 | maintenance bill from the property service company | D003 | 1 | 0.699 |

Results: 7 of 8 queries ranked the expected document first, and 8 of 8 within the top 3. Query latency was 17–61 ms, and loading the cached model took about 0.2 s. Measured latency, here and in every retrieval mode, includes the per-call index compatibility and freshness checks (Qdrant scrolls comparing document hashes), not only the vector search.

**Scenario isolation:** the same query in different scenarios returned only that scenario's chunks, even though `D001`–`D003` exist in every scenario.

**Smoke test:** it covers:
- real 384-dim vectors that are L2-normalized
- a 600-word query that is measured above 512 tokens and rejected
- multi-chunk splitting with the real tokenizer at 64/16
- index, search, isolation and idempotency checks, plus re-indexing a changed document, all in a temporary collection that is removed afterwards
- (Checkpoint 7) the real cross-encoder ranking a relevant passage above an irrelevant one, and all six retrieval
  configurations on the server. With the identifier query `NW-118`, BM25 and hybrid rank both documents that
  quote it first; plain dense retrieval ranks the unrelated quote D005 second. The reranker test is skipped if
  the reranker is not cached.

## Tests

| Kind | Command | Uses |
|---|---|---|
| Unit | `uv run pytest -m unit --cov=...` | fake deterministic embeddings, mocked Qdrant client, a tiny in-memory `tokenizers` model |
| Integration | `uv run pytest -m integration` | Qdrant local mode (`:memory:`) with the real scenario files; all retrieval modes, filters, isolation, stale and incompatible indexes, the evaluation dataset |
| Smoke (opt-in) | `$env:LEDGERWIZARD_SMOKE="1"; uv run pytest -m smoke -v` | real models (embedding and reranker) and real server; skipped otherwise |
