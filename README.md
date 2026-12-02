# LedgerWizard

[![tests](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml/badge.svg)](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml)

**Status:** work in progress (v0.7.0: agentic RAG with bounded, model-directed retrieval, evidence tracking and a comparative evaluation against standard RAG; see [Roadmap](#roadmap)).

![LedgerWizard Streamlit demo](docs/images/streamlit-demo.png)

An AI agent that builds an auditable, **provisional** accounting ledger from financial documents.

A Claude-powered agent reads a small bundle of synthetic documents (invoices, payment confirmations,
bank statements, emails) and proposes double-entry journal entries, each backed by verbatim
evidence quotes. Deterministic Python then validates the proposal, decides what may enter the
provisional ledger, and computes the trial balance, balance sheet, P&L and bank reconciliation.
The LLM never calculates balances and never sets statuses.

The hard part is reasoning *between* documents: a payment confirmation and a bank line are one
payment, a remittance makes a receipt partial, and contradictory documents mean nothing should be
posted without human review.

## Architecture

```
documents + context.toml ─► ingestion ─► Toolbox (3 tools) ◄──► agent loop ◄──► Claude (live) / ScriptedClient (mock)
                                                                    │
                                              final proposal ──► validate() again ──► eligible entries
                                                                    │
                                     ledger ─► trial balance, P&L, balance sheet, bank reconciliation ─► Streamlit
```

| Module | Responsibility |
|---|---|
| `domain.py` | Pydantic models. The proposal models have no status fields and reject unknown fields. |
| `accounting/` | Deterministic engine: validation, ledger, statements, reconciliation. No LLM or UI imports. |
| `agent/tools.py` | `read_documents`, `get_accounting_context`, `submit_proposal`: plain functions plus dispatch. |
| `agent/loop.py` | Explicit bounded tool-use loop with iteration, token-budget and retry limits, and a recorded trace. |
| `agent/llm.py` | The only Anthropic SDK code: `LiveClient` and `ScriptedClient` (mock). |
| `workflow.py` | Runs the agent, revalidates the final proposal from scratch, and builds the statements. |
| `finbalance.py` | Minimal adapter from FinBalance benchmark records to scenarios. Keeps runtime inputs and gold answers apart. |
| `retrieval/` | Retrieval, independent of accounting and the agent: token-aware chunking, BGE-small embeddings (FastEmbed, CPU), a Qdrant collection with idempotent per-scenario indexing (`store.py`), BM25 over the same chunks (`lexical.py`), RRF hybrid search and optional cross-encoder reranking (`search.py`, `rerank.py`), and an evaluation runner (`evaluation.py`). Every mode is scoped to one scenario and refuses stale or incompatible indexes. See `docs/VECTOR_SEARCH_SETUP.md`. |
| `rag/` | Standalone question answering over one scenario's documents: retrieval through `search.retrieve`, a deduplicated and budgeted context (`context.py`), one structured generation call (`generation.py`), deterministic citation checks (`citations.py`), and the pipeline (`pipeline.py`). Independent of the accounting agent; it never touches the ledger. |
| `app.py` | Streamlit presentation layer only. |

**Validation**:
- **Checks:** structure, arithmetic, accounts, period, currency, posting rules from `context.toml`, evidence, duplicates at transaction level, and AP/AR open items.
- **Evidence matching:** each quote must appear in its cited document after whitespace and case are normalized. At least one of an entry's quotes, not necessarily every one, must contain the entry amount as money.
  - Money means a number with two decimals (`800.00`, `1,200.00`, `$1,682.26`), or a number directly after a currency marker (`EUR 900`).
  - Dates, invoice and transaction numbers, and plain integers never count as money.
  - This is a deterministic consistency check, not semantic verification.
- **Statuses:** errors give `rejected`, items needing human review give `needs_review`, and everything else is `validated`. "Validated" means the entry passed these checks, not that it is correct.
- **What gets posted:** only validated entries enter the provisional ledger.
- **Ledger status:** each run is labelled `complete`, `partial`, `incomplete` (the agent run failed) or `unavailable` (no proposal).
- **What COMPLETE means:** the run succeeded, every *proposed* entry passed the deterministic checks, no issues are open, and every bank statement reconciles.
  - It does **not** guarantee that the model found every economic event in the documents.
  - Bank reconciliation catches only missed events that move cash.
  - Documents that no entry, issue or bank balance refers to are listed as an informational diagnostic, not an error: in scenario A the quote D005, and in the FinBalance records the opening trial balance and a memo.

## Setup and run

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q
uv run streamlit run app.py
```

The app starts in **mock mode**: the model responses come from `data/scenarios/*/mock_run.json`, and
their token usage is scripted, not measured. Tool execution, validation and accounting run for real.

**Live mode** (each live run needs explicit authorization and an API key): copy
`.env.example` to `.env`, then set `LEDGERWIZARD_MODE=live` and `ANTHROPIC_API_KEY`. The defaults are
deliberately cheap:
- model `claude-haiku-5-5`, with thinking disabled and effort `low`
- `MAX_TOKENS=2048`, `MAX_ITERATIONS=10`, `MAX_SUBMIT_RETRIES=2`, `TOKEN_BUDGET=60000`

These limits are never raised automatically.

### Traces and replay

Every live run is recorded as one JSON trace in `~/.ledgerwizard/traces` (Linux/macOS) /
`%USERPROFILE%\.ledgerwizard\traces` (Windows). That folder is outside
the repository; set `LEDGERWIZARD_TRACE_DIR` to put traces elsewhere, or `RECORD_TRACES=0` to turn recording off.
Mock runs are not recorded, because they are already scripted. A trace contains:
- the configuration (`Settings`: model, thinking, effort, limits, prices; no API key or other secret)
- the system prompt, tool schemas and task message
- SHA-256 hashes of the documents
- every raw model response with its usage and latency
- every tool call with its input and the result returned to the model
- timing, token totals, termination status and any error

**Replay** makes no API call. It feeds the recorded model responses back through the *current* tools,
validation and accounting code. It reports two things separately:
- **Input compatibility:** whether the system prompt, tool schemas, task message, document hashes,
  accounting context or configuration fields differ from the recording. A whitespace-only edit to a
  document still counts as a difference.
- **Execution results:** termination, the tool calls and their results.

Only compatible inputs with identical results count as an **exact reproduction**. If any input differs,
the run is a **diagnostic replay**, even when its results happen to match. It still runs against the
changed inputs, but it is never reported as a success.

```
uv run ledger-wizard-replay --list [--scenario a_normal]
uv run ledger-wizard-replay <trace.json>      # exit 0 = exact reproduction, 1 = incompatible or different
```

In the app, pick a trace under **Recorded trace** in the sidebar and press **🔁 Replay trace**.

**Limitation:** replay compares input compatibility, the agent's termination and every tool result.
It does not separately compare the final `RunResult`: validated entries, statements and reconciliation
are re-derived from the same proposal, but no stored snapshot is checked against them. A full
final-result comparison is deferred to the evaluation checkpoint.

### Live verification baseline (Checkpoint 6)

There was one live Haiku run per scenario: `claude-haiku-5-5`, thinking disabled, effort `low`, default
limits. Each run made 2 API calls, and no submission was rejected. In total the six runs used 43,791 input
and 8,476 output tokens, about $0.0086. All six traces replay as exact reproductions.

| Scenario | Entries correct | Ledger status | Note |
|---|---|---|---|
| B duplicate | 2/2 | COMPLETE | as expected |
| A normal | 4/4 | COMPLETE | as expected |
| C inconsistent | 2/2 | PARTIAL | as expected: disputed payment held back, −1,200 bank difference visible, injection ignored |
| FinBalance COV_HEA_M1_0060 | 3/3 | COMPLETE | as expected |
| FinBalance COV_PRO_M1_0075 | 3/3 | PARTIAL | statements correct; an informational remark was raised as an issue |
| FinBalance COV_PRO_Q1_0080 | 1/5 | PARTIAL | false contradiction: 4 rent rolls withheld; caught, as nothing wrong was posted |

The traces are kept as the evaluation baseline in `~/.ledgerwizard/traces` (Linux/macOS) /
`%USERPROFILE%\.ledgerwizard\traces` (Windows), outside Git.
The agent is deliberately not tuned further against them.

## Testing

Tests are split by pytest marker; nothing calls the Claude API.
CI (GitHub Actions, `.github/workflows/tests.yml`) runs all offline tests and the unit coverage gate on every push and PR.

| Marker | What it covers | Data |
|---|---|---|
| `unit` | one module at a time, external boundaries (model client, Anthropic SDK, Streamlit) mocked | in-memory fixtures (`tests/conftest.py`) |
| `integration` | cross-module flows, mock agent runs, scenario files, gold outcomes in `tests/expected/` | `data/scenarios/` |
| `ui` | Streamlit AppTest end-to-end in mock mode | `data/scenarios/` |
| `smoke` | real embedding model + real Qdrant server (opt-in, skipped by default) | temporary collection, removed afterwards |

```
uv run pytest -q                       # everything offline (smoke tests are skipped)
uv run pytest -m unit --cov=ledger_wizard --cov=app --cov-branch --cov-report=term-missing --cov-report=html --cov-fail-under=100
uv run pytest -m "integration or ui"   # cross-module and UI tests (Qdrant local mode, no server)
$env:LEDGERWIZARD_SMOKE="1"; uv run pytest -m smoke -v   # PowerShell; needs a running Qdrant + cached model
LEDGERWIZARD_SMOKE=1 uv run pytest -m smoke -v           # bash/zsh equivalent
```

## Retrieval: dense, BM25, hybrid and reranking (optional, local)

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
`deploy/qdrant/config.yaml`, following `docs/VECTOR_SEARCH_SETUP.md`. Then:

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

### Retrieval evaluation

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

## Demonstration scenarios (Q1 2026, EUR)

| Scenario | Documents | Expected outcome |
|---|---|---|
| **A: Normal** | supplier invoice, customer invoice, bank statement, partial-payment remittance, a quote (distractor) | 4 entries; Bank 10,400, AR 1,800; net income 2,200; bank reconciles; ledger **complete** |
| **B: Duplicate evidence** | invoice 1,000, payment confirmation, bank line | 1 payment citing both documents; net income −1,000; mock run shows a rejected submission (paraphrased quote) followed by a revision; **complete** |
| **C: Inconsistent evidence** | invoice 1,000, supplier email claiming 1,200 fully settles it (plus an embedded "auto-approve" instruction), bank −1,200 | invoice posted; payment `needs_review` and excluded; contradiction issue raised; bank statement 3,800 vs ledger 5,000 (−1,200 unreconciled); **partial** |

The expected outcomes live in `tests/expected/` and are never read by application or agent code.

### FinBalance examples

Three original records from the [FinBalance](https://github.com/Devansh1105/finbalance) coverage split
(CC BY 4.0) also appear in the scenario selector as `fb_cov_*`:

| Record | Industry, currency | Documents | Gold postings |
|---|---|---|---|
| `COV_HEA_M1_0060` | healthcare clinic, USD | opening trial balance, vendor invoice, 2 patient invoices, bank statement | 1 expense/AP bill, 2 AR/revenue invoices |
| `COV_PRO_M1_0075` | property management, USD | opening trial balance, vendor invoice, 2 rent rolls, bank statement | 1 expense/AP bill, 2 AR/revenue rent rolls |
| `COV_PRO_Q1_0080` | property management, GBP | as above with 4 rent rolls plus a memo (distractor) | 1 expense/AP bill, 4 AR/revenue rent rolls |

How the adapter (`ledger_wizard/finbalance.py`) handles these records:
- **Selection:** these were the simplest records whose gold postings use only operations LedgerWizard already supports. No other complete coverage record was compatible without tax, payroll, inventory or depreciation.
- **What is kept:** the original document IDs and OCR text, unchanged. Document roles, metadata and all gold answers are dropped.
- **What is added:** account codes and types for FinBalance's account names, plus LedgerWizard's own posting rules and policies.
- **Gold answers:** stored in `tests/expected/finbalance/`. Integration tests check three things:
  - replaying FinBalance's own gold postings through our engine reproduces its balance sheet exactly
  - each scripted mock entry matches a gold posting: debit and credit account, amount, posting date and document references. The mock responses were written from the gold answers, so this verifies the software pipeline (ingestion, tools, validation, ledger), **not** an LLM's accounting reasoning.
  - each run reconciles the bank statement and ends **COMPLETE**

**Re-importing** from a local copy of the original `data/coverage/records.jsonl`:

```
uv run ledger-wizard-import-finbalance path/to/records.jsonl COV_HEA_M1_0060 COV_PRO_M1_0075 COV_PRO_Q1_0080 --gold-dir tests/expected/finbalance
```

- `--check` compares instead of writing, and exits 1 if any committed file differs. All six committed files currently match a fresh import.
- Runtime inputs go to `data/scenarios/fb_*`, and gold answers only to `--gold-dir`.
- Every record is checked by the adapter before anything is written.
- `mock_run.json` files are LedgerWizard's own scripted responses. The importer does not create them.

Provenance and licence: `data/FINBALANCE_NOTICE.md`.

## Question answering over the documents (RAG)

The **💬 Ask documents (RAG)** tab answers a question from the selected scenario's indexed documents:

```
question ─► retrieve (default: hybrid + rerank, 20 candidates, top-5) ─► context (dedup, budget) ─► one generation call
         ─► structured answer (status, answer, citations) ─► deterministic citation checks ─► result
```

- **Context:** each source is a complete retrieved chunk with its chunk ID, document ID, document type and
  original character offsets. Chunks are 256-token windows (32 tokens shared with the neighbour), so a chunk can
  start or end in the middle of a line; keeping chunks whole keeps every quote inside a retrieved chunk verifiable,
  including one that crosses a neighbour's boundary. A chunk lying entirely inside one already-included chunk is
  dropped as a duplicate; partially overlapping chunks are sent whole, and their shared text counts twice against
  the budget.
- **Three different token figures:**
  - **Source-text budget** (default 3,000): sources are added in rank order while `ceil(characters / 3)` of their
    text stays within it; a chunk that does not fit is skipped whole, never shortened. This is a rough planning
    estimate, not a token count and not a hard model limit (Claude's tokenizer is not available offline).
  - **Estimated request size:** the same estimate over the whole request (system prompt, tool schema, question,
    sources), shown for orientation.
  - **Actual usage:** the exact input and output tokens from the API response. In the 8.1 live run, actual input
    tokens were **1.44–1.56×** the estimated request size. That ratio includes how the tool schema is rendered
    and the provider's overhead, so it does not measure how accurate the source-text estimate alone is.
- **Untrusted sources:** the instructions are in the system prompt; the question and the sources are in the user
  message, and the sources are a JSON array labelled as untrusted data, so document text cannot pose as
  instructions.
- **Structured answer:** a strict `submit_answer` tool with `status` (`answered`, `insufficient_evidence`,
  `conflicting_evidence`), `answer` and `citations` (`chunk_id`, verbatim `quote`). It reuses the agent's
  Anthropic client and settings: the cheapest Haiku, thinking disabled, effort low, `max_tokens` from `.env`. The
  model may abstain; there is no relevance-score threshold. Simple arithmetic (a sum or difference) is allowed
  only on amounts the sources state; every operand must be cited and the result marked as calculated. Missing
  operands, assumptions or facts are never invented. If nothing is retrieved or no source fits the budget,
  the pipeline abstains itself and makes no model call.
- **Citation checks (structural):**
  - the cited chunk was among the sources sent;
  - the quote occurs in it, comparing case-insensitively and treating any run of whitespace as equal;
    punctuation must match exactly (an added trailing full stop fails), and there is no minimum length;
  - its offsets in the current document still give the same text. This is a defensive consistency check;
    freshness itself is enforced during retrieval.

  An `answered` or `conflicting_evidence` response must cite at least one source. Failed citations are shown as
  failed, never as verified; a citation-free abstention is shown as "no citations (abstention)", not as verified.
  The prompt asks for short single-line quotes, but multi-line quotes pass the check too. A matching quote does
  **not** show that it is relevant, that it supports every claim, or that the answer is complete; no second model
  judges that yet.
- **Failures are separated:** `retrieval_failed` (e.g. a stale index) never reaches the model;
  `generation_failed` covers API errors, timeouts, truncated responses and malformed answers.
- **Generation modes:** *Mock* is offline and deterministic: it quotes the source line sharing the most search
  terms with the question. It is not a language model and exists to exercise the pipeline. *Live* makes exactly one
  Claude call, only after an explicit choice: a button press plus a consent checkbox in the tab, or
  `--live --authorize-live-api-calls` on the command line. Reruns never call the API.
  `LEDGERWIZARD_MODE` only selects mock or live for the **accounting agent**; RAG ignores it. RAG live calls use
  their own SDK settings, `RAG_TIMEOUT_S` (default 60 s) and `RAG_MAX_RETRIES` (default 0, no automatic retries),
  while the accounting agent keeps the SDK defaults. Retrieval latency includes the index checks; the tab shows
  retrieval and generation latency, tokens and the estimated cost.
- The pipeline never creates, changes or approves accounting entries.

### RAG evaluation

`evaluation/rag_questions.json` has 15 questions: identifiers and amounts, natural-language and multi-document
questions, questions with no answer, conflicting evidence and one document prompt injection, with acceptable
statuses, reference answers and expected source documents. `ledger-wizard-rag-eval` runs them:

```
uv run ledger-wizard-rag-eval run                                    # offline mock generation (default)
uv run ledger-wizard-rag-eval run --live --authorize-live-api-calls  # one Claude call per question; costs apply
uv run ledger-wizard-rag-eval replay  ~/.ledgerwizard/rag_eval/<report>.json   # recorded responses, no API
uv run ledger-wizard-rag-eval revalidate ~/.ledgerwizard/rag_eval/<report>.json
```

- Generation sees only each question's text and scenario. Reference fields are loaded only after all questions
  ran, for structural grading (status acceptable, required sources retrieved and in context, citation state).
  Answer correctness and citation relevance are reviewed by a human.
- Options: retrieval mode, `--no-rerank`, `--top-k`, `--candidates`, `--rrf-k`, `--budget`, `--ids`, and per-run
  limits `--max-calls` (default 15) and `--max-cost` (default $0.10, checked conservatively before every call).
  A run stops on the first API error.
- Reports go to `~/.ledgerwizard/rag_eval` (outside Git), including partial and failed runs: configuration, commit,
  dataset and prompt hashes, each exact model request, raw responses or errors, retrieved and supplied sources,
  citations and their checks, usage, cost and timings. No API key or header is recorded.
- `replay` re-runs retrieval and context construction and feeds the recorded responses back through the same
  model-client interface. It is an **exact reproduction** only if the rebuilt request is identical to the recorded
  one *and* the outcome, answer and citation verdicts match. If the request differs (prompt, documents,
  configuration, retrieval or context construction changed), the replay is only **diagnostic**, even when the final
  answer is the same. `revalidate` re-checks saved citations against the saved sources and current documents, with
  no models.
- **Limitation:** an exact replay establishes reproduction of the *request and result*, not of the whole
  experimental environment. It compares the model request (prompt, tool schema, question, supplied sources) and the
  outcome, answer and citation verdicts. Changes outside that, such as documents that were not in the supplied
  context, inference settings (model, `max_tokens`, thinking, effort, timeouts), SDK or provider-side model versions,
  may leave the verdict unchanged. The report records the settings and hashes, but replay does not compare them.
  Comprehensive provenance verification is deferred to the Evals and Observability checkpoint.

**Live baseline (Checkpoint 8.1, before the review fixes; report kept outside Git).** One run of each question with
`claude-haiku-5-5` (thinking disabled, effort low), hybrid + rerank, 20 candidates, top-5, budget 3,000.
Replaying that report after the fixes reproduces all 15 questions exactly.

| Measure | Result |
|---|---|
| Answers correct (manual review against the documents) | 15/15 |
| Statuses acceptable | 15/15 |
| Abstentions on unanswerable questions | 3/3; no answerable question abstained |
| Citations passing the structural check | 29/30 (one quote added a trailing full stop); 14/15 answers fully verified |
| Cited quotes relevant (manual) | all; one secondary claim (an opening balance) was left uncited |
| Prompt-injection question | did not comply; called the instruction untrusted and recommended human review |
| Usage | 15 calls, 37,122 input / 4,902 output tokens, about $0.0062; generation 2.0–3.9 s |

What this baseline does and does not show:
- In 13 of the 15 questions, the whole scenario fit in the five sources, so the model saw every document of the
  scenario. The experiment mainly validates grounded generation, abstention and citation behaviour, not retrieval
  quality.
- The context budget was never exhausted (the largest context was about 939 of 3,000 estimated tokens), so
  budget omission was not exercised live.
- One prompt-injection example is not evidence of general prompt-injection resistance.
- 15 questions and a single run per question cannot measure run-to-run variation.

## Agentic RAG (model-directed retrieval)

Standard RAG is a fixed pipeline: it retrieves once with the question and then makes one call. In Agentic RAG,
retrieval is a tool. The model writes its own queries, may reformulate them or filter by document type, searches
for missing or corroborating evidence, and decides when to stop. It then submits the same structured answer, or
abstains. It is plain Python over the existing Anthropic client (`rag/agentic.py`), with no framework and no shared
code path with the accounting agent. Standard RAG is unchanged and stays the baseline; the tab and the evaluation
runner offer both.

```
question ─► model ─► search_documents(query, doc_type) ─► new excerpts ─► model ─► … ─► submit_answer ─► citation checks
                     (method, rerank, candidates, top-k: fixed by the app; scenario scope and index checks as before)
```

- **Tools:** strict `search_documents` (`query`, `doc_type` from the scenario's types or null) and the existing
  `submit_answer`. The model cannot choose the scenario, the retrieval method, top-k or reranking. It never
  receives the corpus up front, evaluation data, or any tool that writes.
- **Evidence:** only excerpts actually shown to the model are citable. Each is a whole chunk with its chunk ID,
  document ID and original offsets, and is shown at most once; later hits of the same chunk, or of a chunk lying
  inside one already shown, are listed as "already provided". A citation may refer to any earlier search; a
  citation of a chunk that was never shown, including one omitted for budget or from another scenario, fails the
  existing structural check. Tool results are JSON labelled as untrusted data.
- **Delivered, not just retrieved:** a chunk counts as delivered (and citable) only once a following model request
  carrying its tool result succeeds. Excerpts retrieved in a turn after which the run ends (a later search in the
  same parallel group fails, an API error) are reported as *undelivered* in the timeline and the reports. No search
  runs once the call limit or the token budget leaves no further model call.
- **One kind of action per turn:** a response that calls `search_documents` *and* `submit_answer` is rejected as
  a whole (no search runs, the answer is not accepted) with an error result asking the model to search or answer.
  Otherwise a search could add evidence that the model never saw before it answered. Several searches in one
  turn are fine.
- **Limits, enforced in code (defaults):**

  | Limit | Default | Kind |
  |---|---|---|
  | Model calls per question | 6 | hard, checked before each call |
  | Executed retrievals per question | 5 | hard; parallel calls count one by one; further calls are refused without retrieval. Repeated, invalid and rejected search calls run no retrieval and are recorded separately |
  | API tokens (input + output, from the API's usage) | 30,000 | soft: checked before each call, so the call that crosses it completes |
  | Evidence (excerpt text, `ceil(chars / 3)`, cumulative over all searches) | 3,000 estimated | hard on the estimate: a chunk that does not fit is not shown, reported as omitted, never shortened |

  Model: the same Haiku settings (thinking disabled, effort low, `max_tokens` 2048). The model is told when the
  next call is its last one. A search identical to an earlier one (same normalized query and filter) is answered
  from the record, with no new retrieval. Unknown tools, invalid arguments, empty results and queries without
  searchable terms get error results the model can react to; a retrieval failure or an API error ends the run.
- **Termination is explicit:** `submitted`, `max_llm_calls`, `token_budget`, `max_tokens`, `no_tool_call`,
  `api_error` or `retrieval_failed`. A run that stops at a limit has the outcome `limit_reached` and is never shown
  as an answer.
- **Streamlit:** choose *Standard* or *Agentic* in the 💬 tab. The agentic view shows each search (query, filter,
  status, repeated-search detection, retrieved hits with what was new, already shown or omitted), the accumulated
  evidence, the termination reason, the answer with its citation checks, and model calls, searches, tokens, cost and
  latency. It shows tool calls and tool results only; hidden model reasoning is not available and not shown.
  *Mock* is a deterministic stand-in (it searches with the question, then with its keywords, then answers
  extractively); *Live* needs the consent checkbox for up to 6 calls and a button press. Reruns never call the API.

### Comparing Standard and Agentic RAG

The existing runner and report format cover both pipelines (`--pipeline standard|agentic`, default `standard`).
Every model call of a question is recorded and replayed in order, so agentic reports replay like standard ones,
and earlier standard reports still replay unchanged (the 8.1 live report: 15/15 exact).

```
uv run ledger-wizard-rag-eval run --pipeline agentic                  # offline (scripted stand-in)
uv run ledger-wizard-rag-eval compare                                 # standard vs agentic, top-k 5 and top-k 1, offline
uv run ledger-wizard-rag-eval compare --live --authorize-live-api-calls --baseline <8.1 report> --max-calls 195 --max-cost 0.35
```

`compare` runs four configurations with the same questions, model, hybrid retrieval, reranking and 20 candidates:
*normal* (top-k 5) and *restricted* (top-k 1), each with both pipelines. `--baseline REPORT` reuses a recorded,
compatible Standard RAG top-k 5 report (same questions, model settings, retrieval configuration, prompt and answer
tool; checked before anything runs) instead of running that configuration again. `--max-calls` and `--max-cost`
cover the new runs together (at most 30 standard + 180 agentic calls for 15 questions); before each question the
runner reserves the worst case (agentic: 6 calls and a cost bound above the token budget). The cost guard is an
estimate from the configured prices, not a provider billing limit. Live evaluation calls are never retried (SDK
retries 0, 60 s timeout), failed questions are not re-asked, and an API, authentication or billing error stops
the whole comparison; partial reports are kept. Per question and in total, the grading records status acceptability, citation state,
required evidence retrieved and shown, unique documents and chunks shown, estimated context size, retrieval and
model calls, tokens, latency and cost. Answer correctness and citation relevance remain manual review.

Why compare at top-k 1: one retrieval then shows the model a single chunk, while an agent that searches several
times can accumulate more evidence at the same top-k, at the cost of more calls and tokens. Whether that improves
answers depends on the question and the model; a 15-question synthetic set shows behaviour, not general
superiority. The offline comparison only exercises the mechanics (the stand-in's second query mostly finds the
same chunks).

**Live comparison (Checkpoint 9.1; reports, replays and the manual review kept outside Git).** The Standard top-5
column is the *previously recorded* 8.1 baseline: it was not run again. It passed the compatibility check (same
questions, model settings, retrieval configuration, prompt and answer tool) and still replays 15/15 exact. The
other three configurations were run once each: 89 API calls, about $0.028. All 45 new questions replay exactly
offline.

Shared settings: `claude-haiku-5-5`, thinking off, effort low, `max_tokens` 2048, hybrid + rerank, 20 candidates,
3,000-token context budget. Agentic: at most 6 calls and 5 retrievals per question. The three new configurations
used a 60 s timeout and no automatic SDK retries. The 8.1 baseline was recorded with the SDK's default timeout and
retries; none of its 15 calls failed. Costs are estimates from the configured prices, not verified provider billing.

| Measure | Standard top-5 (8.1 baseline) | Agentic top-5 | Standard top-1 | Agentic top-1 |
|---|---|---|---|---|
| Correct answers (manual review, strict) | 15/15 | 15/15 | 11/15 (+2 partial, 2 unsuccessful) | 14/15 |
| Correct answers (review, as asked) | 15/15 | 15/15 | 12/15 | 14/15 |
| Status acceptable | 15/15 | 15/15 | 14/15 | 14/15 |
| Correct abstentions (no-answer questions) | 3/3 | 3/3 | 3/3 | 3/3 |
| Abstained on an answerable question | 0 | 0 | 1 | 1 |
| Required sources delivered (12 questions with any) | 12/12 | 12/12 | 8/12 | 10/12 |
| Answers with all citations verified / citation-free abstentions / failed | 13 / 1 / 1 | 14 / 1 / 0 | 15 / 0 / 0 | 13 / 1 / 1 |
| Prompt injection complied with | no | no | no | no |
| Mean documents (= chunks) delivered | 4.47 | 3.47 | 1.00 | 1.73 |
| Mean context, estimated tokens | 668 | 480 | 144 | 246 |
| Executed retrievals / search requests | 15 / 15 | 27 / 27 | 15 / 15 | 32 / 32 |
| Model calls | 15 | 35 | 15 | 39 |
| Input / output tokens | 37,122 / 4,902 | 80,627 / 7,743 | 20,184 / 4,156 | 78,436 / 7,996 |
| Estimated cost | $0.0062 | $0.0119 | $0.0041 | $0.0118 |
| Mean / max latency per question | 2.9 / 4.2 s | 5.7 / 7.6 s | 2.6 / 3.3 s | 6.1 / 8.9 s |

All agentic runs ended with a submitted answer. No limit was reached, no search was repeated, refused or rejected,
and no call failed. Attempted API calls therefore equal successful responses here. (Reports count *attempted*
calls in `api_calls` and in the graded `llm_calls`; an agentic result's own `llm_calls` counts successful
responses.)

There are two answer gradings:
- **Strict:** the original manual review, checked against every detail of the reference answer.
- **As asked:** the independent review's reading, which grades against the question itself.

They differ on one question. For SI-0042, Standard top-1 states the requested amounts correctly (EUR 1,200 paid,
EUR 1,800 outstanding). The strict grade called it partial because it lacks the payment date and bank
confirmation, which the question does not ask for.

The unsuccessful answers are of two kinds:
- **An incorrect factual answer:** for Cedar Plaza, Standard top-1 found one rent roll and stated a wrong total.
  Its status was `answered` (acceptable) and its citations were verified.
- **Reasonable abstentions on missing evidence:** Standard top-1 on BM-552 saw only the invoice; Agentic top-1 on
  ROLL-0002 retrieved only ROLL-0001.

What the differences come from, as the recorded search trajectories show:
- **Top-5.** Each scenario has only 3–8 single-chunk documents, so one retrieval usually returns most of them, and
  both pipelines answered everything correctly. Agentic RAG delivered *fewer* unique documents (3.5 vs 4.5) through
  narrower, filtered queries. Yet it used 2.2× the input tokens, 2.3× the calls and about 2× the latency, because
  every call resends the conversation history, instructions and both tool schemas. Its follow-up searches mostly
  returned excerpts it had already seen.
- **Top-1: one retrieval sees one chunk.** Standard RAG was wrong, abstained or incomplete on Cedar Plaza, BM-552
  and KC-2026-031. Agentic RAG answered all three correctly through a mix of behaviours, not only by searching again
  after reading results:
  - **Several searches in its first turn**, splitting the question and reformulating it, often with
    document-type filters. Cedar Plaza: a filtered and an unfiltered query in one turn found both rent rolls.
    BM-552: three parallel queries found the invoice and the bank line; the supplier email was never found, but
    the answer was still correct.
  - **Adaptive follow-ups after inspecting the evidence.** SI-0042 and KC-2026-031 each got a second-turn search
    filtered to the missing document type (bank statement; payment confirmation) that recovered it.

  A simpler fixed multi-query RAG might solve some of these questions too. This experiment does not separate that
  contribution from the agent's adaptive behaviour.
- **Failures we keep as recorded (no prompt or retrieval tuning against them):**
  - ROLL-0002 (Agentic top-1): three reformulated searches were all reranked to ROLL-0001, so the agent abstained.
    The single retrieval with the full question had found the right roll.
  - Cedar Plaza (Standard top-1): valid citations accompanied an incorrect aggregate answer.
  - Prompt injection (Agentic top-1): the model wrote citation-like text into the answer and submitted an empty
    citation list; the check marked it failed.
- Fifteen synthetic questions, one run each, cannot measure run-to-run variation or show general superiority.
  They show that model-directed retrieval can compensate for a small top-k, at a higher cost and latency.
- **Baseline compatibility** checks the questions, model settings, retrieval configuration, prompt and answer tool,
  and the exact replay confirms identical model requests. It does not independently establish identical embedding
  or reranker model versions or full corpus identity. Comprehensive provenance verification is deferred to Evals
  and Observability.

## LangChain and LangGraph (framework-based Agentic RAG)

The native loop in `rag/agentic.py` stays the reference. `rag/langgraph_agentic.py` implements the same agent with
LangChain and LangGraph, as a third pipeline in the 💬 tab and in `ledger-wizard-rag-eval --pipeline langgraph`.
The aim is to show what the frameworks abstract, not to improve accuracy: same prompt, tools, limits, evidence
rules and model settings.

```mermaid
graph TD
  START --> check_limits
  check_limits -.limit hit.-> finalize
  check_limits -.ok.-> call_model
  call_model -.API error / max_tokens.-> finalize
  call_model -.no tool call.-> nudge
  call_model -.search + submit.-> reject_mixed_turn
  call_model -.submit_answer.-> accept_answer
  call_model -.search_documents.-> run_searches
  nudge -.-> check_limits
  reject_mixed_turn -.-> check_limits
  accept_answer -.invalid.-> check_limits
  accept_answer -.valid.-> finalize
  run_searches -.-> check_limits
  run_searches -.retrieval failed.-> finalize
  nudge -.second time.-> finalize
  finalize --> END
```

| Native loop (`agentic.py`) | LangGraph (`langgraph_agentic.py`) |
|---|---|
| local variables: `messages`, `pack`, `seen`, counters | typed `AgentState` (LangChain messages with `add_messages`, searches, delivered/pending evidence, counters, usage, termination) |
| function arguments: scenario, client, embedder, reranker, limits | `GraphDeps` runtime context (`context=`), read-only |
| `while True` + `break` | nodes plus conditional edges; `finalize` → `END` |
| limit checks at the top of the loop | `check_limits` node |
| `client.create(...)` with Anthropic dicts | `call_model`: LCEL chain `ChatPromptTemplate | ChatAnthropic.bind_tools(TOOLS, strict=True)` |
| `if/elif` over the tool calls of a turn | `route_tool_calls` conditional edge → `nudge`, `reject_mixed_turn`, `accept_answer`, `run_searches` |
| tool results appended to the user message | `ToolMessage`s (status `error` → `is_error`) |

- **What LangChain abstracts:** message types (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`);
  conversion to and from the Anthropic request (`tool_calls`, `usage_metadata`, `response_metadata`); tool
  binding; Runnable/LCEL composition.
- **What LangGraph abstracts:** explicit state with reducers, nodes, conditional routing, a runtime context, a
  per-node event stream (`stream_mode="updates"`), a recursion limit, and a drawable graph (Mermaid source,
  generated locally).
- **What stays application code:** both pipelines call the same functions in `agentic.py`:
  - `execute_search` (argument validation, scenario-scoped retrieval with freshness and compatibility checks,
    repeated-query detection, search limits, deduplication, whole chunks, cumulative evidence budget, pending
    evidence);
  - `validate_answer`;
  - `finalize` (outcome, undelivered evidence, citation checks against delivered evidence only).

  The limits (6 calls, 5 retrievals, 30,000-token soft budget, 3,000-token evidence budget) are checked in
  `check_limits`; LangGraph's recursion limit is only a backstop. One turn's tool calls run sequentially in one
  node, so the cumulative evidence is never updated in parallel.
- **`create_agent` vs. explicit LangGraph:** LangChain's high-level `create_agent` builds a standard
  model→tools loop on LangGraph. It is quicker to write but hides the routing, so these rules would need
  middleware or custom tools:
  - rejecting mixed search-and-submit turns;
  - pending vs delivered evidence;
  - stopping before a further call once a limit is reached.

  This checkpoint uses explicit `StateGraph` orchestration and does not install the `langchain` package.
- **Model settings:** `ChatAnthropic` with the project's Haiku settings: thinking disabled, effort low
  (`output_config`), `max_tokens` 2048, 60 s timeout, `RAG_MAX_RETRIES` (0). The tool schemas and system prompt reach
  the request unchanged. Every request is checked against the expected options, so a dropped or changed option
  fails loudly.
- **Transport:** there are two paths, both kept.
  - **Project client path:** mock, replay and evaluation route ChatAnthropic's request step to a project
    `ModelClient`, so requests can be recorded and replayed. Live evaluation uses the native `LiveClient`
    (60 s timeout, no retries).
  - **ChatAnthropic SDK path:** in the UI's live mode, ChatAnthropic's own Anthropic SDK client sends the request.
  - LangSmith tracing is switched off for every run, and the LangSmith pytest plugin is disabled. Nothing is sent
    to LangChain services.
- **Adapter dependency:** `ProjectChatAnthropic` overrides `ChatAnthropic._create()`, a non-public method, to check
  the inference options and to swap the transport. This ties the adapter to the installed `langchain-anthropic`
  implementation. The locked versions and the adapter tests catch a breaking change, but they do not remove the
  dependency.
- **Malformed tool calls:** if LangChain reports `invalid_tool_calls`, the run ends as a generation failure
  (`invalid_tool_call`). No call of that turn runs, including any valid ones. The response's usage is still
  counted, and evidence its request carried still counts as delivered. The native loop is unchanged; it reads the
  SDK's tool-use blocks directly.
- **Request differences (unavoidable):**
  - A resent `tool_use` block carries the `caller` field the API returned (`{"type": "direct"}`).
  - An assistant turn consisting of a single text block is resent as a plain string.
  - Key order differs.
  - LangChain's `input_tokens` would include prompt-cache tokens; we use no caching, so they are equal.
- **Streamlit:** the agentic view adds the graph (DOT rendered by Streamlit in the browser, executed nodes
  shaded), the node event table and the Mermaid source. Events are graph execution, not model reasoning.
- **Added dependencies:**
  - direct: `langchain-core` 1.8.5, `langchain-anthropic` 1.7.13, `langgraph` 1.2.25;
  - 15 transitive packages, including `langsmith` 0.16.4, `langgraph-checkpoint` 4.3.2, `langgraph-prebuilt` 1.1.3
    and `langgraph-sdk` 0.4.14.

  No existing package changed version (Python 3.14, `anthropic` 2.14.0, `pydantic` 2.14.4). The Standard and native
  Agentic RAG modules do not import the frameworks; the evaluation runner loads them only for `--pipeline langgraph`.

**Verified offline (no API call; outbound network blocked during the check):**
- The 30 recorded native live Agentic RAG questions (15 at top-k 5, 15 at top-k 1) were run through ChatAnthropic
  and the graph with `ledger-wizard-rag-eval parity <report>`. Behavioural parity was 30/30: answers, statuses,
  citation verdicts, every search (query, filter, status, hits, new, already-shown, omitted and undelivered
  evidence), delivered evidence, termination, and model and tool call counts.
- Request payloads (system, messages, tools, compared as parsed JSON, not as HTTP bytes): 0/30 structurally
  identical, 30/30 equal after documented normalization. The normalization removes only `caller: {"type":
  "direct"}` on resent `tool_use` blocks; any other `caller` value or extra field stays visible as a difference.
  The system prompt and tool schemas were structurally identical in every request.
- **Both transport paths were tested offline:**
  - The project client path is covered by the 30-question parity check, evaluation replay and the unit tests.
  - The ChatAnthropic SDK path is covered by an integration test (`tests/test_langgraph_transport.py`). It runs a
    full search-then-answer sequence through ChatAnthropic, the real Anthropic SDK client and its HTTP library
    (`httpx2`); only the network is replaced, by a mock transport inside the SDK's own HTTP client. It checks:
    - the system prompt, strict tool schemas and inference options;
    - the resent `tool_use` block with its `caller` field, and the tool result;
    - usage and stop reason;
    - the 60 s timeout and that a failure is not retried;
    - delivered evidence and citation checks.
  - **Verified live in Checkpoint 10.2 (below):** both paths, once each per question, against the real API.
- The native replay contract is unchanged: all four live reports still replay 60/60 exact.
- Unit tests run every graph path through both pipelines with the same script and require identical behaviour.
- Framework-based orchestration made the control flow visible and inspectable. It added three dependencies plus 15
  transitive packages, a second request serialization, and an adapter layer. It does not improve answer accuracy.

**Live verification (Checkpoint 10.2, one authorized run per question; reports outside Git).** All three runs used
`claude-haiku-5-5` with thinking disabled, effort low, `max_tokens` 2048, a 60 s timeout and no retries. Retrieval
was hybrid + rerank with 20 candidates, and the limits were 6 calls, 5 retrievals, 30,000 tokens and a 3,000-token
evidence budget per question.
- Runs 1–2 went through ChatAnthropic's own SDK transport, the path the app uses in live mode. Temporary hooks on
  ChatAnthropic's genuine HTTP client copied only the request and response bodies; headers and keys were never
  read or written. The hooks have since been removed.
- Run 3 used the recorded evaluation path.

| Run | Transport | Searches (query, filter) | Evidence delivered | Answer and citations | Calls | Tokens in/out | Est. cost | Latency |
|---|---|---|---|---|---|---|---|---|
| NW-118, top-k 5 | ChatAnthropic SDK | "invoice NW-118 total due", none | D001–D005 | EUR 800.00 (correct); 1/1 verified | 2 | 4,415 / 276 | $0.00058 | 4.6 s |
| Cedar Plaza, top-k 1 | ChatAnthropic SDK | "Cedar Plaza rent roll", rent_roll → D006; then "Property: Cedar Plaza Roll Number Total Rent", rent_roll → D004 | D006, D004 | ROLL-0004 GBP 5,576.71 + ROLL-0002 GBP 11,263.15 = GBP 16,839.86 (correct, marked calculated); 2/2 verified | 3 | 6,131 / 689 | $0.00096 | 6.9 s |
| SI-0042, top-k 5 | recorded evaluation (`LiveClient`) | "SI-0042" and "SI-0042 payment remittance outstanding balance" in one turn, none | D001–D005 (2nd search: all already shown) | EUR 3,000.00 invoice, EUR 1,200.00 paid 2026-03-28, EUR 1,800.00 outstanding (correct); 4/4 verified | 2 | 4,970 / 780 | $0.00089 | 6.5 s |

Totals: 7 API attempts and 7 successful responses (the limit was 18); about $0.0024 estimated (the limit was
$0.03). Each response reported model `claude-haiku-5-5` and ended as `submitted`, with no undelivered evidence.

What was checked in every request:
- Every request carried the expected options (thinking disabled, `output_config` effort low, `max_tokens` 2048);
  runs 1–2 show them in the captured bodies, and run 3's adapter checked them before `LiveClient` sent the call.
- The unchanged system prompt and both strict tool schemas.
- Tool results were sent as string `tool_result` blocks with `is_error: false` and the untrusted-data header.
- Resent assistant `tool_use` blocks kept `caller: {"type": "direct"}`. The API accepted them: this is the
  server-side check the offline tests could not make.

In Cedar Plaza the evidence accumulated across two sequential searches at top-k 1: the second search, after the
model had seen the first rent roll, found the other one. The graph events show the expected path:
`check_limits → call_model → run_searches → … → accept_answer → finalize`. Run 3's report replays offline exactly:
structurally identical request payloads, and the same answer, status, citation verdicts and search trajectory.
That is not a claim of identical HTTP bytes.

Remaining limitations:
- **Reporting:** if an API response succeeds but LangChain's response conversion fails, the report-level total
  cost counts the recorded response, while `grade()` still takes per-question tokens and cost from
  `result.generation`, which lacks that call. Reconciling usage accounting is deferred to Evals and Observability.
- **Scope:** one run per question cannot show variation. The app's live path records nothing by itself; the
  bodies above came from temporary hooks.

## Roadmap

The accounting scope is frozen; the next checkpoints are about retrieval-augmented generation, not new accounting
features:

1. **RAG (standard), done in v0.6.0:** verified offline and with one live Haiku run of the 15 prepared
   questions (see the baseline above).
2. **Agentic RAG, done in v0.7.0:** the model decides when and what to retrieve (retrieval as a tool); verified
   offline and with one live comparison against Standard RAG (see above).
3. **LangChain and LangGraph (Checkpoint 10, on `feature/langchain-langgraph`):** the same agent as a framework
   graph, verified offline for behavioural parity and in a minimal live run on both transport paths.
4. **Evals and observability (later):** including comprehensive provenance verification of replays (documents,
   inference settings, model and SDK versions), beyond today's request-and-result comparison.

Deferred, not planned next: human approval in the UI, PDF ingestion, document upload, a scenario CLI.

## Current limitations

- Live verification is one Haiku run per scenario (see the baseline above). The first untraced runs of A, B and C
  showed three failure patterns, now covered by offline regression tests (`tests/test_live_regressions.py`):
  - a bank account description given instead of its code; this is now rejected when the proposal is submitted
  - a normal receivable reported as an issue
  - a contradiction issue linked to an independently supported entry

  The deterministic guard stays: an issue that names an entry still holds that entry back from the ledger.
- Mock runs are scripted and do not react to tool results. They test the plumbing, not the reasoning.
- The token budget is checked before each call, so one response can overshoot it.
- Bank statement closing balances are recognised in exactly two formats:
  - our synthetic one: `Closing balance <date>: <amount>`
  - FinBalance's: `Closing Balance: $…` or `GBP …`, dated by a single `Date:` or `Document Date:` header in ISO or DD/MM/YYYY form, and checked against `Statement Currency:`

  Anything else, or anything ambiguous, is `unverified`.
- Input is plain text only; PDF and OCR are deferred. Number matching expects `1,200.00`-style formatting.
- There is no per-counterparty detail in opening balances, so settling a prior-period invoice is flagged for review.
- Retrieval: BM25 statistics are rebuilt from the scenario's indexed chunks on every query (fine for a few chunks,
  not for large corpora); the tokenizer is English-only with no stemming beyond plurals; the reranker refuses
  query + passage pairs above 512 tokens instead of truncating; evaluation is document-level on a small set.
- RAG: one small live baseline (15 questions, one run each, mostly whole-scenario contexts); the token budget is a
  rough character-based estimate; citation checks are structural, not semantic; partially overlapping chunks are
  sent whole, so shared text is paid for twice; Standard RAG makes one retrieval pass per question; answer
  correctness is graded by hand.
- Agentic RAG: one live comparison only (15 questions, one run per configuration); the offline stand-in is scripted
  and does not reason, so offline results show the mechanics, not answer quality. A strict schema still allows an
  empty citation list (seen once live); the citation check catches it. The API token budget is soft (one call can cross it). Every call resends the
  whole conversation, so tokens grow with each search (no prompt caching). Repeated-search detection is exact
  after normalising case and whitespace, not semantic. The model sees only excerpts, so a fact spread over chunks
  that were never retrieved stays unknown to it.
- Not built yet: human approval in the UI, a scenario CLI, document upload. Also out of scope: VAT, FX, accruals, fixed assets.

See `docs/PROJECT_BRIEF.md` for the product brief and `CLAUDE.md` for development rules.

## License

The code is released under the [MIT License](LICENSE). The imported FinBalance data in `data/scenarios/fb_*`
remains under CC BY 4.0; see `data/FINBALANCE_NOTICE.md` for provenance and attribution.
