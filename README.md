# LedgerWizard

[![tests](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml/badge.svg)](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml)

LedgerWizard is an AI-engineering project in two parts:
- **Accounting agent:** an LLM agent proposes double-entry journal entries from financial documents, and
  deterministic code decides what may enter a provisional ledger.
- **Question answering:** the same documents can be queried with three RAG pipelines (standard, native agentic and
  LangGraph-based), each producing cited answers.

**Status:** v0.11.0, adding evaluation and observability: provenance manifests, reconciled usage, local
OpenTelemetry tracing, a bounded LLM-judge runner and two small authorized live experiments (previous release
v0.10.0: durable LangGraph conversations with memory and human-in-the-loop review). Checkpoint 14 (bounded
multi-agent review) is on branch `feature/multi-agent`, awaiting review.

**Scope is intentionally limited:**
- synthetic documents and three small records from the FinBalance benchmark;
- statements are labelled *provisional*;
- no VAT, FX or accruals;
- not production accounting software.

The goal is to show how to build, constrain, test and evaluate LLM components honestly.

![LedgerWizard Streamlit demo](docs/images/streamlit-demo.png)

## What it demonstrates

- **Tool-using agent with deterministic guardrails.**
  - Claude proposes entries backed by verbatim evidence quotes.
  - Python validates structure, arithmetic, accounts, posting rules, evidence, duplicates and open items.
  - Python, not the model, sets every status and computes the trial balance, P&L, balance sheet and bank
    reconciliation.
- **Recorded, replayable runs.** Live runs are traced. Replay feeds the recorded responses through the current
  code with no API call, and reports input compatibility separately from execution results.
- **Local retrieval.**
  - Token-aware chunking, BGE-small embeddings in Qdrant, BM25, RRF hybrid search and cross-encoder reranking.
  - Every search is scoped to one scenario and refuses a stale or incompatible index.
- **Three RAG pipelines over the same retrieval:**
  - **Standard:** one retrieval, one structured generation call.
  - **Native agentic:** a plain-Python loop where the model writes its own searches.
  - **LangGraph:** the same agent as an explicit `StateGraph` with `ChatAnthropic`.

  All three produce a status (answered, insufficient or conflicting evidence) and citations, which are checked
  deterministically against the evidence actually delivered to the model.
- **Model Context Protocol (MCP).** The same retrieval also runs as a read-only stdio MCP server bound to one
  scenario, built with the official Python SDK 2.x (protocol 2026-07-28). It exposes a typed `search_documents` tool
  and two resources. The LangGraph agent can use it in place of in-process retrieval while keeping evidence,
  budgets and citation checks in the host. A configuration example for external MCP hosts is included (not
  tested with one).
- **Bounded multi-agent review (opt-in).** The LangGraph agent becomes a researcher whose answer a separate
  reviewer model accepts, sends back once for revision, or holds. A deterministic supervisor (code, not a model)
  decides; limits are shared by both roles. Offline demonstration in the app; see
  [docs/MULTI_AGENT.md](docs/MULTI_AGENT.md).
- **Memory, persistence and human review (opt-in).** The LangGraph agent can run as a conversation thread:
  - SQLite checkpoints with JSON-only state;
  - a bounded history of published answers, which is never treated as evidence;
  - threads bound to their scenario, documents and settings;
  - an optional `interrupt()` review after the deterministic checks. Approve or reject; resuming makes no model call
    or search;
  - per-thread serialization of follow-ups, decisions and deletions, each tied to the checkpoint the user saw.

  The stateless pipeline stays the default and the evaluation reference.
- **Bounded execution and evaluation.**
  - Call, retrieval, token and evidence budgets are enforced in code.
  - An evaluation runner with recording, structural grading, exact/diagnostic replay, native-vs-LangGraph
    behavioural parity, and global stops on API, model-integration or retrieval-infrastructure failures.
- **Evaluation and observability.**
  - Versioned provenance manifests: compatible, incompatible or partially verifiable. Unknown facts are never
    treated as verified or filled in from current metadata.
  - Usage and cost reconciled from recorded exchanges, including failures after a response, which are kept as
    explicit failed-question records.
  - Grading uses the references a run was graded with, and annotations are tied to the candidates they grade.
  - Durable reports (written before the first call and after each question) and a bounded LLM-judge runner
    (`ledger-wizard-rag-eval judge`; mock by default, live only with explicit authorization; one live run).
  - Two live experiments, each run once: the 15 questions end to end through LangGraph with MCP retrieval and local
    tracing (about $0.011), and a Claude Sonnet 5.5 judge over 60 recorded answers (about $0.45), compared with
    three AI assistant reviews.
  - Replay of citation verdicts and of accounting final results.
  - Deterministic metrics with denominators; human, assistant and judge annotations kept apart.
  - Local-only OpenTelemetry spans (GenAI conventions, no content; replays are labelled as replays).
  - A read-only Streamlit view over saved reports and traces.
- **Offline-first testing.** 100% unit line and branch coverage is enforced. No test calls the Claude API, and live
  runs happen only with explicit authorization.

## Architecture

```mermaid
graph LR
  subgraph Accounting
    D[documents + context.toml] --> T[3 read/submit tools]
    T <--> L[bounded agent loop]
    L <--> M1[Claude / scripted client]
    L --> V[deterministic validation] --> S[provisional ledger, statements, reconciliation]
  end
  subgraph Retrieval
    D --> I[chunk + embed + index: Qdrant] --> R[dense / BM25 / hybrid + rerank]
  end
  subgraph RAG
    R --> SR[Standard RAG]
    R --> AR[native Agentic RAG]
    R --> LG[LangGraph Agentic RAG]
    SR & AR & LG --> C[citation checks against delivered evidence]
  end
  S & C --> UI[Streamlit]
```

Layering:
- `domain` ← `accounting` ← `agent` ← `workflow` ← `app.py`.
- `retrieval/` depends only on ingestion and the domain.
- `rag/` uses retrieval and the model clients, never the accounting engine.
- Only `agent/llm.py` imports the Anthropic SDK, and LangChain/LangGraph appear only in three `rag/` modules.

## Technology

- **Core:** Python 3.14, uv, Pydantic, the Anthropic Python SDK (`claude-haiku-5-5`, thinking disabled, effort low).
- **Retrieval:** Qdrant, FastEmbed (BGE-small, CPU), rank-bm25, an ONNX cross-encoder reranker.
- **Frameworks:** LangChain Core, langchain-anthropic, LangGraph; the MCP Python SDK (stdio).
- **App and testing:** Streamlit, pytest with coverage, GitHub Actions.

## RAG pipelines compared

| | Standard RAG | Native Agentic RAG | LangGraph Agentic RAG |
|---|---|---|---|
| Who decides what to retrieve | the pipeline (the question is the query) | the model, via a strict `search_documents` tool | same as native |
| Model calls per question | 1 | up to 6 | up to 6 |
| Orchestration | fixed function | explicit Python loop | `StateGraph` nodes and conditional edges |
| Model interface | project client | project client | `ChatAnthropic`, LCEL, LangChain messages |
| Evidence rules | budgeted whole chunks | the same, cumulative over searches; pending vs delivered | same as native (shared executor) |
| Citations checked against | supplied sources | delivered evidence only | delivered evidence only |

Details:
- Standard RAG: [docs/RAG.md](docs/RAG.md)
- Native Agentic RAG: [docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md)
- LangGraph Agentic RAG: [docs/LANGCHAIN_LANGGRAPH.md](docs/LANGCHAIN_LANGGRAPH.md)

## Verified results (small, synthetic; one run per configuration)

All live runs used Haiku. Costs are estimates from the configured prices.
- **Accounting agent (6 live runs, about $0.0086).**
  - 5 runs were economically correct. One of them is `PARTIAL` only because of an informational issue.
  - One run (COV_PRO_Q1_0080) failed: a false contradiction held back 4 rent rolls, and nothing wrong was posted.
  - A separate rerun with identical inputs held all its entries for review.
  - All 7 traces replay exactly. See [docs/ACCOUNTING_AGENT.md](docs/ACCOUNTING_AGENT.md).
- **Standard RAG (15 questions, about $0.0062):** 15/15 answers correct on manual review, 29/30 citations
  structurally valid, all three no-answer questions correctly abstained.
- **Standard vs Agentic RAG** (same 15 questions; top-k 5 and top-k 1 per retrieval):

  | | Standard k=5 | Agentic k=5 | Standard k=1 | Agentic k=1 |
  |---|---|---|---|---|
  | Correct (strict / as asked) | 15 / 15 | 15 / 15 | 11 / 12 | 14 / 14 |
  | Required sources delivered (of 12) | 12 | 12 | 8 | 10 |
  | Model calls | 15 | 35 | 15 | 39 |
  | Estimated cost | $0.0062 | $0.0119 | $0.0041 | $0.0118 |

  At top-k 1 the agent recovered multi-document evidence that a single retrieval missed, at about 2.5–3× the cost.
  At top-k 5 both were correct, and the agent cost more. One agent failure (ROLL-0002) and one Standard RAG wrong
  aggregate with valid citations are kept as recorded. See [docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md).
- **LangGraph:**
  - Offline, the 30 recorded native agentic questions reach 30/30 behavioural parity through `ChatAnthropic` and
    the graph. Request payloads are equal after one documented normalization (a `caller` field LangChain echoes
    back).
  - Live, 3 questions were all correct (7 API calls): two through ChatAnthropic's own transport and one through
    the recorded evaluation path. See [docs/LANGCHAIN_LANGGRAPH.md](docs/LANGCHAIN_LANGGRAPH.md).
- **Conversation memory and human review (one live run, 6 API attempts, about $0.0024):**
  - Three questions in one thread; two follow-ups without the invoice number were resolved through memory.
  - Three correct answers and 8 structurally valid citations.
  - The third answer paused for review, was restored after reopening SQLite, and was approved with no model call.
  - The first answer already contained the follow-up amounts, and top-k 5 retrieved all five scenario documents.
    See [docs/MEMORY_HITL.md](docs/MEMORY_HITL.md#live-verification-checkpoint-122).

None of this measures run-to-run variation or shows that one approach is generally better; the frameworks add
visibility, not accuracy.

## Quick start

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q              # offline tests, no API calls
uv run streamlit run app.py   # demo app, mock mode by default
```

- **Accounting tab:** pick scenario A, B or C and press **Run agent**. Mock mode replays scripted model responses;
  tools, validation and accounting run for real.
- **Retrieval and RAG tabs:** these need a local Qdrant server and the embedding and reranker models in the local
  cache ([docs/VECTOR_SEARCH_SETUP.md](docs/VECTOR_SEARCH_SETUP.md)). Index the scenario in the 🔎 tab, then ask
  questions in the 💬 tab with the Standard, Agentic or LangGraph pipeline. For LangGraph, **Memory: Conversation
  thread** keeps a checkpointed conversation (`~/.ledgerwizard/memory`), optionally with human review
  ([docs/MEMORY_HITL.md](docs/MEMORY_HITL.md)).
- **MCP:** `uv run ledger-wizard-mcp demo --scenario a_normal --query "invoice NW-118"` launches the server over
  stdio and shows discovery, resources and structured tool calls. `ask` runs a mock LangGraph question through it.
  See [docs/MCP.md](docs/MCP.md).
- **Offline evaluation:** `uv run ledger-wizard-rag-eval run --pipeline langgraph` (also `compare`, `replay`,
  `parity`, `analyze`); reports are written to `~/.ledgerwizard/rag_eval`. `uv run ledger-wizard-observe demo`
  writes local traces to `~/.ledgerwizard/telemetry`; the 📈 tab shows both.
- **Live mode** needs an API key in `.env` (see `.env.example`). The default mode is `mock`.
  - **RAG** (all three pipelines): every live run needs an explicit choice, either a one-use confirmation in the
    💬 tab (it covers one run of exactly the shown settings and question, or one conversation turn, and resets
    afterwards) or `--live --authorize-live-api-calls` on the command line.
  - **Accounting agent:** with `LEDGERWIZARD_MODE=live`, **Run agent** is enabled only by a confirmation for that
    single run, which resets after the run. Mock runs and replays need none.

  The defaults are deliberately cheap (Haiku, `max_tokens` 2048), and limits are never raised automatically.

## Testing and reliability

| Marker | Covers |
|---|---|
| `unit` | one module, boundaries mocked; **100% line and branch coverage enforced** |
| `integration` | cross-module flows over the scenario files, Qdrant in local mode, scripted models, an offline SDK-transport test |
| `ui` | Streamlit AppTest end-to-end in mock mode |
| `smoke` | real embedding and reranker models with a real Qdrant server (opt-in: `LEDGERWIZARD_SMOKE=1`) |

```
uv run pytest -m unit --cov=ledger_wizard --cov=app --cov-branch --cov-fail-under=100
```

CI (GitHub Actions) runs the offline suite and the coverage gate on pushes to `main` and on pull requests.

Reliability measures:
- Statuses and balances come from deterministic code only.
- Budgets are enforced in code.
- A retrieval preflight runs before the first model call.
- Live evaluation never retries automatically.
- Replays distinguish exact reproduction from diagnostic runs.

The methodology and its limits are in [docs/EVALUATION_METHODOLOGY.md](docs/EVALUATION_METHODOLOGY.md).

## Limitations (summary)

- **Small evidence base:** tiny synthetic datasets, one live run per configuration (15 unique questions), and
  answer quality from AI assistant reviews and one LLM-judge run. They agree on 57 of 60 correctness grades, but
  agreement is not proof of correctness: the evaluators share references and rubric, and most are Claude models. No
  human grades exist, and nothing is statistically significant.
- **Prompt injection is mitigated, not prevented.** Read-only tools, scenario isolation, deterministic validation,
  citation checks and bounds limit what injected text can do. Delimiting and "untrusted" labels alone do not
  stop it.
- **Citation checks are structural.** A verified quote does not prove the answer is correct or complete.
- **The LangGraph adapter overrides a non-public LangChain method**, so it is version-coupled. Parity cannot detect
  defects in the code both agentic pipelines share.
- **MCP:** a stdio, local-only server. Only the LangGraph pipeline uses it, and it starts one server process per
  question run.
- **Conversation memory** is a local single-user, single-process demo: a trusted SQLite file (deletion is
  logical, not forensic erasure), a recency window of 4 answers, and one minimal live run of stateful mode.
- **Historical provenance is partial:** runs recorded before Checkpoint 13 lack model revisions and scenario
  fingerprints.
- **Deferred:** remote MCP, PDF/OCR input, VAT, FX and accruals.

Full list: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Documentation

| Document | Contents |
|---|---|
| [docs/ACCOUNTING_AGENT.md](docs/ACCOUNTING_AGENT.md) | validation rules, scenarios, FinBalance records, traces and replay, live baseline, the separate rerun |
| [docs/RETRIEVAL.md](docs/RETRIEVAL.md) | chunking, dense/BM25/hybrid search, reranking, retrieval evaluation |
| [docs/VECTOR_SEARCH_SETUP.md](docs/VECTOR_SEARCH_SETUP.md) | local Qdrant and model setup |
| [docs/RAG.md](docs/RAG.md) | Standard RAG, context budget, citation contract, evaluation runner, 8.1 live baseline |
| [docs/AGENTIC_RAG.md](docs/AGENTIC_RAG.md) | native agentic loop, limits, evidence rules, the Standard vs Agentic live comparison and its review |
| [docs/LANGCHAIN_LANGGRAPH.md](docs/LANGCHAIN_LANGGRAPH.md) | framework implementation, transport paths, parity and live verification |
| [docs/MCP.md](docs/MCP.md) | MCP server and client, roles, trust boundaries, local vs MCP retrieval, host configuration, verification |
| [docs/MEMORY_HITL.md](docs/MEMORY_HITL.md) | threads, bounded memory, SQLite checkpoints, interrupt/resume review, consent, demos |
| [docs/MULTI_AGENT.md](docs/MULTI_AGENT.md) | researcher, reviewer and deterministic supervisor; shared limits, demonstrations, prepared live check |
| [docs/EVALS_OBSERVABILITY.md](docs/EVALS_OBSERVABILITY.md) | provenance manifests, usage accounting, metrics, annotations, judge, local OpenTelemetry tracing, live experiments, evaluator comparison |
| [docs/EVALUATION_METHODOLOGY.md](docs/EVALUATION_METHODOLOGY.md) | replay verdicts, parity terms, scripted vs real evidence, prompt-injection boundaries, cost accounting |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | all known limitations and deferred work |
| [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md), [CLAUDE.md](CLAUDE.md) | product brief and development rules |

## Roadmap

1. Accounting agent with deterministic validation, traces and replay (v0.1–v0.4); retrieval (v0.3–v0.5).
2. Standard RAG (v0.6.0) and Agentic RAG (v0.7.0).
3. LangChain and LangGraph (v0.8.0).
4. Model Context Protocol: retrieval as a stdio MCP server used by the LangGraph agent (v0.9.0).
5. Memory, persistence and human-in-the-loop: checkpointed conversation threads and interrupt/resume review
   (v0.10.0).
6. Evaluation and observability: provenance manifests, usage reconciliation, local OpenTelemetry tracing, a
   live LangGraph + MCP verification and a live LLM judge compared with assistant reviews (v0.11.0).
7. Bounded multi-agent review: researcher, reviewer and a deterministic supervisor with one revision and shared
   limits (Checkpoint 14 and 14.1, in review; one 3-question live verification).

## License

The code is released under the [MIT License](LICENSE). The imported FinBalance data in `data/scenarios/fb_*`
remains under CC BY 4.0; see `data/FINBALANCE_NOTICE.md` for provenance and attribution.
