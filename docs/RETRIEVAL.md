# Retrieval: dense, BM25, hybrid and reranking

Standalone, local retrieval over one scenario's documents, and its evaluation. Moved from the README.


This is **standalone retrieval**: it ranks document chunks and shows them. It is **not RAG**, because no language model reads the retrieved chunks or generates an answer, and the accounting agent doesn't use retrieval.

```
dense (BGE embeddings in Qdrant) ─┐                          candidate depth N per retriever
                                  ├─ RRF fusion (hybrid) ─► candidate set ─► [cross-encoder rerank] ─► final top-k
BM25 (same indexed chunks)       ─┘
```

- **Dense:** `BAAI/bge-small-en-v1.5` (384-dim, quantized ONNX) in a local Qdrant server; cosine similarity.
- **BM25:** [`rank-bm25`](https://github.com/dorianbrown/rank_bm25) (Apache-2.0, pure Python + numpy) over the
  *same chunks* that Qdrant stores, loaded per query, with Lucene's non-negative IDF (Okapi's IDF turns negative
  for terms in more than half of the 3–8 chunks a scenario has). No extra search server. The tokenizer is built
  for accounting text: lower-case; `1,200.00` → `1200.00` (plus `1200` for whole amounts); identifiers kept whole
  *and* split (`NW-118` → `nw-118`, `nw`, `118`); dates and account numbers kept whole; a short stop-word list; a
  plural `-s` stripped. BM25 returns nothing when no query term occurs, unlike dense search.
- **Hybrid:** Reciprocal Rank Fusion, `Σ 1 / (k + rank)` over the dense and BM25 rankings (k = 60 by default,
  configurable). Raw cosine and BM25 scores are never combined, because their scales are unrelated. Chunks are
  deduplicated by chunk identity (the Qdrant point id), and every result keeps its component ranks and scores.
- **Reranking (optional):** `Xenova/ms-marco-MiniLM-L-6-v2`, FastEmbed's ONNX export of
  `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, English, MS MARCO passage ranking, 6 layers, 512-token
  input, about 91 MB, CPU only). It rescores the whole candidate set; the final top-k is cut afterwards. Its scores
  are logits that order passages for one query, not probabilities. FastEmbed's only quantized cross-encoder is a
  0.57 GB multilingual model, so this small English one on FastEmbed's supported path was chosen.
- Candidate depth (default 20, at most 50) and final top-k (default 5) are separate settings.

Every mode refuses to run if:
- the index is **stale**, i.e. built from different document content (changed, added, removed or emptied documents are detected by SHA-256), or
- the index was built with another model, other dimensions, another distance or another chunking.

So results and character offsets always refer to the current documents. Every current demo document (68–242 tokens) fits in one default 256-token chunk. Multi-chunk splitting is exercised by tests, which use smaller chunk sizes.

Retrieval needs a local Qdrant server. Install it and start it from the template in
`deploy/qdrant/config.yaml`, following [`VECTOR_SEARCH_SETUP.md`](VECTOR_SEARCH_SETUP.md). Then:

```
uv run ledger-wizard-retrieval index
uv run ledger-wizard-retrieval search a_normal "price offer for office furniture"            # dense
uv run ledger-wizard-retrieval search a_normal "NW-118" --mode bm25
uv run ledger-wizard-retrieval search a_normal "partial payment" --mode hybrid --rerank --candidates 20 --top-k 5
```

The first use downloads the 65 MB embedding model (and, the first time reranking is used, the 91 MB reranker) to
`~/.ledgerwizard/models/fastembed` (Linux/macOS) / `%USERPROFILE%\.ledgerwizard\models\fastembed` (Windows).

**Semantic search tab.** The Streamlit app has a **🔎 Semantic search** tab for the selected scenario.

What it shows:
- the embedding and reranking models, dimensions, chunking, collection, Qdrant URL and a link to the Qdrant Dashboard
- whether Qdrant is reachable, and how many chunks are indexed for this scenario

What you can do:
- index or re-index the scenario with an explicit button
- pick an example query, or type your own
- choose **Dense**, **BM25** or **Hybrid**, optionally with reranking
- set the final top-k, the candidate depth, the RRF constant and a document-type filter
- **compare all six configurations** for the same query in one table (results, rank of the expected document,
  retrieval / reranking / total latency)

Each result shows its final rank and score, every applicable component (dense rank and cosine, BM25 rank and
score, RRF score, rerank logit), the document, chunk and character offsets. Every result expands to the full chunk
and its metadata. Retrieval, reranking and total latency are shown separately.

Example queries show which document is expected and report the rank it actually reached. One is a deliberately
kept **known dense miss**: the customer-payment question ranks the remittance advice 3rd with dense retrieval.
Hybrid search keeps it 3rd; the cross-encoder lifts it to 2nd; BM25 alone misses it.

How the tab handles startup and problems:
- Opening the app never downloads a model or indexes anything.
- BM25 needs no model at all; dense and hybrid search load the embedding model, reranking loads the reranker,
  each once, on first use.
- If a model isn't cached yet, downloading it needs explicit consent.
- If Qdrant is unreachable, the index is missing or stale, or the collection is incompatible, a message is shown
  instead of an error. Results are shown only for the exact parameters, scenario and index they were computed for.

## Retrieval evaluation

`evaluation/retrieval_queries.json` holds 49 queries over the six scenarios: 43 with relevant documents (exact
identifiers, amounts, supplier/customer names, paraphrases, the known dense miss, metadata-filtered queries) and 6
with **no** relevant document. The expected document IDs live only there, apart from the runtime data, and are read
only by the evaluation. Reproduce with:

```
uv run ledger-wizard-retrieval eval              # in-memory Qdrant: reproducible, touches no server collection
uv run ledger-wizard-retrieval eval --server --json results.json
```

Results (document level, top-k 5, 20 candidates, RRF k 60; CPU, warm latency, median of 3 runs per query):

| Config | Recall@1 | Recall@3 | Recall@5 | MRR | Misses | Median ms | p95 ms |
|---|---|---|---|---|---|---|---|
| dense | 0.748 | 0.973 | 1.000 | 0.938 | 0 | 5 | 7 |
| dense + rerank | 0.795 | 1.000 | 1.000 | 0.965 | 0 | 156–254 | 316–404 |
| BM25 | 0.795 | 0.977 | 0.977 | 0.954 | 1 | 2 | 3–4 |
| BM25 + rerank | 0.795 | 0.977 | 0.977 | 0.954 | 1 | 17–18 | 41–42 |
| hybrid | 0.771 | 1.000 | 1.000 | 0.950 | 0 | 8–9 | 27–32 |
| hybrid + rerank | 0.795 | 1.000 | 1.000 | 0.965 | 0 | 170–199 | 309–370 |

Latency ranges are two runs on the same machine. Recall@1 cannot reach 1.0 when a query has several relevant
documents.

MRR by category: BM25 is perfect on identifiers and amounts (1.000) but misses the paraphrase-only remittance
question. Dense is perfect on paraphrases but weakest on identifiers (0.875) and amounts (0.833). Hybrid keeps
identifiers high (0.917), amounts at 1.000, paraphrases at 0.962, and misses nothing. The cross-encoder raises
the overall MRR to 0.965 and lifts the known miss from rank 3 to 2. On exact identifiers it is slightly *worse*
than BM25 (0.958 vs 1.000), plausibly because it was trained on prose questions; and it costs 150–250 ms per query
for 20 candidates on CPU, against under 10 ms without it.

Queries with no relevant document: dense and hybrid always return 5 results; BM25 returns nothing for 4 of 6. The
top rerank logit is about −11 on these queries and about +2.2 on answerable ones. That gap suggests a usable
"no answer" threshold, but the logits are uncalibrated and 6 queries are far too few to set one.

Cold start (separate from the warm figures): loading the cached embedding model takes about 0.2–0.9 s and the
reranker about 0.2 s; the first query embedding about 100 ms against about 4 ms warm. Downloads are one-time:
65 MB and 91 MB.

How to read these numbers (methodology; counts checked against the dataset):
- **Recall@5 is saturated.** 38 of the 43 ranked queries have at most five documents in scope (a scenario has 3–8
  single-chunk documents; a document-type filter narrows it further). Dense and hybrid search always return the
  top 5 of the scope, so for those queries every relevant document is necessarily in the top 5.
- **Recall@3 and Recall@1 are saturated for some queries too.** All 5 metadata-filtered queries have exactly one
  document in scope, so even Recall@1 is trivially 1.0 for them; 16 queries (scenarios B and C, plus the filtered
  ones) have at most three documents in scope.
- **Dense + rerank and hybrid + rerank score the same set.** With 20 candidates and at most 8 chunks per scenario,
  both pass *every* chunk in scope to the cross-encoder, which then decides the order alone. That is why their
  metrics are identical here; on a larger corpus their candidate sets would differ.
- **MRR and the early-rank metrics carry the signal**, but 43 queries over 6 tiny scenarios, written by the author
  of the system, is a very small set: differences of one or two queries are not statistically meaningful. The
  configuration was not tuned on this set, and the results above are the original run.

Measured retrieval latency includes the per-call index compatibility and freshness checks (Qdrant scrolls that
compare document hashes), not only the search itself.

Unit tests alone must keep **100% line and branch coverage** of `src/ledger_wizard` and `app.py`
(HTML report in `htmlcov/`). No `pragma: no cover` exclusions.
