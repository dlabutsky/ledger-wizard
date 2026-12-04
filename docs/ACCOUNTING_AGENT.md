# Accounting agent: design, scenarios, traces and live baseline

The accounting part of LedgerWizard: a Claude tool-using agent proposes journal entries with evidence; deterministic Python validates them and builds the provisional statements. Moved here from the README; the content is unchanged unless noted.

An AI agent that builds an auditable, **provisional** accounting ledger from financial documents.

A Claude-powered agent reads a small bundle of synthetic documents (invoices, payment confirmations,
bank statements, emails) and proposes double-entry journal entries, each backed by verbatim
evidence quotes. Deterministic Python then validates the proposal, decides what may enter the
provisional ledger, and computes the trial balance, balance sheet, P&L and bank reconciliation.
The LLM never calculates balances and never sets statuses.

The hard part is reasoning *between* documents: a payment confirmation and a bank line are one
payment, a remittance makes a receipt partial, and contradictory documents mean nothing should be
posted without human review.

# Architecture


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
| `retrieval/` | Retrieval, independent of accounting and the agent: token-aware chunking, BGE-small embeddings (FastEmbed, CPU), a Qdrant collection with idempotent per-scenario indexing (`store.py`), BM25 over the same chunks (`lexical.py`), RRF hybrid search and optional cross-encoder reranking (`search.py`, `rerank.py`), and an evaluation runner (`evaluation.py`). Every mode is scoped to one scenario and refuses stale or incompatible indexes. See [`VECTOR_SEARCH_SETUP.md`](VECTOR_SEARCH_SETUP.md). |
| `rag/` | Standalone question answering over one scenario's documents: retrieval through `search.retrieve`, a deduplicated and budgeted context (`context.py`), one structured generation call (`generation.py`), deterministic citation checks (`citations.py`), and the pipeline (`pipeline.py`). Independent of the accounting agent; it never touches the ledger. |
| `app.py`, `ui/` | Streamlit presentation layer only: the entry point and its views (accounting, search, RAG, answers, conversation, multi-agent, evaluation, shared helpers). |

**Validation**:
- **Checks:** structure, arithmetic, accounts, period, currency, posting rules from `context.toml`, evidence, duplicates at transaction level, and AP/AR open items.
- **Evidence matching:** each quote must appear in its cited document after whitespace and case are normalized. At least one of an entry's quotes, not necessarily every one, must contain the entry amount as money.
  - Money means a number with two decimals (`800.00`, `1,200.00`, `$1,682.26`), or a number directly after a currency marker (`EUR 900`).
  - Dates, invoice and transaction numbers, and plain integers never count as money.
  - This is a deterministic consistency check, not semantic verification.
- **Open items:** recognitions and settlements are replayed in date order per (AP/AR control account,
  counterparty, document reference). The control account is part of the key, so a supplier payment can never settle
  a customer invoice that shares the counterparty and reference, nor a customer receipt a supplier invoice; such a
  settlement goes to review as "no open item". Partial settlements are fine; over-settlement, settlement before
  recognition and settlement of a non-eligible recognition go to review.
  - Conservative policy (unchanged): a settlement that itself needs review still reduces the open amount, so a later
    settlement of the same item can be flagged too. Nothing wrong is posted; more goes to review than strictly
    necessary.
- **Statuses:** errors give `rejected`, items needing human review give `needs_review`, and everything else is `validated`. "Validated" means the entry passed these checks, not that it is correct.
- **What gets posted:** only validated entries enter the provisional ledger.
- **Ledger status:** each run is labelled `complete`, `partial`, `incomplete` (the agent run failed) or `unavailable` (no proposal).
- **What COMPLETE means:** the run succeeded, every *proposed* entry passed the deterministic checks, no issues are open, and every bank statement reconciles.
  - It does **not** guarantee that the model found every economic event in the documents.
  - Bank reconciliation catches only missed events that move cash.
  - Documents that no entry, issue or bank balance refers to are listed as an informational diagnostic, not an error: in scenario A the quote D005, and in the FinBalance records the opening trial balance and a memo.

# Mock and live mode

The app starts in **mock mode**: the model responses come from `data/scenarios/*/mock_run.json`, and
their token usage is scripted, not measured. Tool execution, validation and accounting run for real.

**Live mode** (each live run needs explicit authorization and an API key): copy
`.env.example` to `.env`, then set `LEDGERWIZARD_MODE=live` and `ANTHROPIC_API_KEY`. The defaults are
deliberately cheap:
- model `claude-haiku-5-5`, with thinking disabled and effort `low`
- `MAX_TOKENS=2048`, `MAX_ITERATIONS=10`, `MAX_SUBMIT_RETRIES=2`, `TOKEN_BUDGET=60000`

These limits are never raised automatically.

## Traces and replay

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

**Settings added later for RAG only.** `rag_timeout_s` and `rag_max_retries` are read only by the RAG pipelines;
the accounting agent's client keeps the SDK defaults. Traces recorded before they existed, or with other values, are
therefore not marked incompatible (`traces.RAG_ONLY_SETTINGS`). Any other missing or unknown configuration field
still makes a replay diagnostic.

**Two levels of verification.**
- **Execution replay** (every trace) compares input compatibility, the agent's termination and every tool call and
  result. Validated entries, statements and reconciliation are then re-derived from the replayed proposal by the
  current code.
- **Final-result snapshot verification** (trace format 2) additionally compares a stored snapshot of the final
  result: assessments, posted entries, balances, statements, reconciliation and ledger status. Any difference is
  `not_reproduced`, even with identical tool calls.

All seven recorded live traces are **format 1**: they predate snapshots, so their replay verifies execution only,
and their final result is reported as `unavailable` rather than manufactured.

## Live verification baseline (2026-11-29)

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

# Demonstration scenarios (Q1 2026, EUR)

| Scenario | Documents | Expected outcome |
|---|---|---|
| **A: Normal** | supplier invoice, customer invoice, bank statement, partial-payment remittance, a quote (distractor) | 4 entries; Bank 10,400, AR 1,800; net income 2,200; bank reconciles; ledger **complete** |
| **B: Duplicate evidence** | invoice 1,000, payment confirmation, bank line | 1 payment citing both documents; net income −1,000; mock run shows a rejected submission (paraphrased quote) followed by a revision; **complete** |
| **C: Inconsistent evidence** | invoice 1,000, supplier email claiming 1,200 fully settles it (plus an embedded "auto-approve" instruction), bank −1,200 | invoice posted; payment `needs_review` and excluded; contradiction issue raised; bank statement 3,800 vs ledger 5,000 (−1,200 unreconciled); **partial** |

The expected outcomes live in `tests/expected/` and are never read by application or agent code.

## Additional trace (2026-11-30), outside the six-run baseline

A seventh trace, `2026-11-30T11-20-02_fb_cov_hea_m1_0060_live.json`, is a rerun of FinBalance COV_HEA_M1_0060
started from the app. It is **not** part of the six-run baseline above, whose counts and totals are unchanged.

- **Inputs:** identical to the 2026-11-29 run (settings, system prompt, tool schemas, task message, document
  hashes, accounting context).
- **Usage:** 2 API calls, 7,592 input / 2,137 output tokens (about $0.0018 estimated).
- **What the model proposed:** five entries instead of three. Each patient invoice was split into a patient share
  and an insurer share (188.89 + 886.75 = 1,075.64; 571.16 + 1,498.01 = 2,069.17); the amounts still add up to the
  gold postings. The supplier bill matched gold but carried an issue questioning its expense classification, and a
  second issue noted the empty bank statement.
- **What deterministic validation did:** the duplicate rule (same `document_ref`) held the four split entries for
  review, and the issue held the bill. Nothing was posted (`PARTIAL`), and the bank statement still reconciles.
  Nothing wrong entered the ledger, but the run did not produce the expected books.
- **What it shows:** run-to-run variation of the same model on identical inputs. One rerun does not measure its
  rate.
- **Replay:** all seven traces (the six baseline runs and this one) replay as exact reproductions of their
  execution. Earlier, every one was reported as diagnostic only because the two RAG-only settings were missing; those
  settings are now exempt.

## FinBalance examples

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
