# LedgerWizard

[![tests](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml/badge.svg)](https://github.com/dlabutsky/ledger-wizard/actions/workflows/tests.yml)

**An LLM proposes; deterministic code decides; every recorded run can be replayed.**

**Status:** v0.13.0 is the final release of this completed portfolio project. New here? Read the
[architecture guide](docs/ARCHITECTURE_GUIDE.md).

Bookkeeping from documents is a good test of whether a language model can be trusted with consequential work. The
task is to turn a bundle of invoices, bank statements, remittance advices and supplier e-mails into double-entry
journal entries, and to answer questions about the same documents. Mistakes are expensive. The documents also contain
duplicates, contradictions and an injected instruction, and the model cannot be relied on to notice.

LedgerWizard lets Claude do what it is good at (reading documents, proposing entries, finding evidence) and keeps
every decision that matters in plain Python. Validation, posting, balances and statement status are decided by code.
The result is a small, fully tested system whose behaviour can be checked offline. It is not production accounting
software: the documents are synthetic, plus three small records from the FinBalance benchmark, and every statement
is labelled *provisional*.

![LedgerWizard Streamlit demo](docs/images/streamlit-demo.png)

## Architecture

```mermaid
flowchart TB
  DOCS[("Scenario documents and accounting context")]:::store
  subgraph ACC["Accounting agent"]
    LOOP["Bounded agent loop<br/>3 strict tools"]:::det --> VAL["Deterministic validation<br/>sets every entry status"]:::det
    VAL --> BOOKS["Provisional ledger, statements,<br/>bank reconciliation"]:::det
  end
  subgraph RET["Retrieval"]
    IDX["Chunk, embed, index"]:::det --> QD[("Qdrant")]:::store
    QD --> SRCH["Dense + BM25, RRF,<br/>cross-encoder rerank"]:::det
  end
  LLM(["Claude: proposes entries,<br/>writes searches, answers"]):::llm
  subgraph QA["Question answering"]
    RAG["RAG pipelines: standard, agentic,<br/>LangGraph, multi-agent review"]:::det --> CIT["Structural citation checks<br/>against delivered evidence"]:::det
    RAG --> SQL[("Conversation threads:<br/>SQLite checkpoints")]:::store
  end
  MCP[["MCP retrieval server<br/>stdio subprocess"]]:::ext
  UI["Streamlit app: app.py + ui/"]:::ui
  EVAL["Recording, replay, parity,<br/>usage, optional tracing"]:::det
  OUT[("Reports, traces, spans<br/>~/.ledgerwizard")]:::store
  DOCS --> LOOP
  DOCS --> IDX
  LOOP <--> LLM
  LLM <--> RAG
  SRCH --> RAG
  SRCH -. "same code,<br/>separate process" .-> MCP
  MCP -. "validated results" .-> RAG
  BOOKS --> UI
  CIT --> UI
  LOOP -. "live runs: traces" .-> EVAL
  RAG -. "evaluation runs: recorder" .-> EVAL
  EVAL --> OUT
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef ext fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-dasharray:5 3
  classDef ui fill:#f3f4f6,stroke:#6b7280,color:#111827
```

Purple: the model decides (tool calls, proposed entries, searches, answer status and citations). Blue: deterministic
code (entry statuses, posting, citation verification, limits and publication gates). Green: persistent state. Orange,
dashed: a separate process.

**Start here:** the [architecture guide](docs/ARCHITECTURE_GUIDE.md) walks through each part with one diagram per topic.
Standalone diagrams: [system architecture](docs/diagrams/architecture.svg),
[RAG pipelines compared](docs/diagrams/rag-pipelines.svg).

Layering rules (they held in an import scan by the independent audit): `domain` ← `accounting` ← `agent` ←
`workflow` ← `ui` ← `app.py`; `retrieval` never imports accounting or the agent; `rag` never imports the accounting engine;
only `agent/llm.py` imports the Anthropic SDK.

## What it demonstrates

- **Guardrails around a tool-using agent.** The model proposes entries with verbatim evidence quotes through strict
  tools. Code checks structure, arithmetic, accounts, posting rules, evidence, duplicates and open items. It sets
  every entry status, and recomputes the ledger and statements after the run. Model flags can only downgrade a status.
- **Retrieval done carefully.** Token-aware chunking with exact offsets, BGE embeddings in Qdrant, BM25 and
  reciprocal-rank fusion, cross-encoder reranking. Every search is scoped to one scenario and refuses a stale index.
- **Four question-answering designs over the same retrieval:**
  - one-shot Standard RAG;
  - a plain-Python agent that writes its own searches;
  - the same agent as a LangGraph `StateGraph`;
  - an optional researcher–reviewer workflow with a deterministic supervisor.

  In all four the model proposes the answer status and its citations; code checks the citations structurally against
  the evidence the model actually received (delivered only once a request carrying it has succeeded). The stateless
  pipelines return answers with failed citations flagged; conversation threads and the multi-agent workflow publish
  only answers that pass their gates.
- **Integration patterns.**
  - The retrieval also runs as a read-only stdio MCP server, whose results the agent validates before using them.
  - Conversation threads have SQLite checkpoints, bounded memory and an interrupt-and-resume human review step.
  - Spending limits and one-use consent are enforced in code.
- **Evaluation and observability.** Recorded runs replay exactly with no API call, and native-to-LangGraph parity is
  checked offline. Supporting this:
  - provenance manifests;
  - usage and cost taken from recorded exchanges;
  - a bounded LLM-judge runner;
  - annotations tied to the exact answers they grade;
  - local OpenTelemetry spans that carry no content.
- **Offline-first engineering.** No test calls the API. 100% unit line and branch coverage is enforced in CI, and
  integration tests use the real SDK over a fake transport, a real MCP subprocess and SQLite.

## Quick start (no API key needed)

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest -q              # offline test suite
uv run streamlit run app.py   # demo app in mock mode
```

- **Accounting tab:** pick a scenario and press **Run agent**. Scripted model responses drive the real tools,
  validation and accounting.
- **Retrieval and question-answering tabs:** these need a local Qdrant server and two cached models
  ([docs/VECTOR_SEARCH_SETUP.md](docs/VECTOR_SEARCH_SETUP.md)). Offline stand-ins replace the model.
- **Command-line tools without a server:** `uv run ledger-wizard-mcp demo --scenario a_normal --query "invoice
  NW-118"` and `uv run ledger-wizard-rag-eval run --pipeline langgraph`. These use in-memory Qdrant, but still need
  the cached models.
- **Live mode:** needs a key in `.env` (see `.env.example`), plus an explicit per-run confirmation in the app or
  `--live --authorize-live-api-calls` on the command line.

## Experimental results

Every live run used `claude-haiku-5-5` (thinking disabled), except the judge, which used `claude-sonnet-5-5`. Each
configuration ran **once**, on 15 developer-written questions and 29 short synthetic documents. Costs are estimates
from configured prices.

| Experiment | Result | Est. cost |
|---|---|---|
| Accounting agent, 6 scenarios | 5 economically correct; 1 failed safely (a false contradiction held 4 entries back; nothing wrong was posted). A rerun of one scenario held all its entries for review. | $0.0086 + $0.0018 |
| Standard vs agentic RAG, top-k 5 and top-k 1 (4 × 15 answers) | correct on AI assistant review 15 / 15 / 11 / 14; at top-k 1 the agent delivered the required sources for 10 of 12 questions against 8 of 12, at about 2.9 times the cost | $0.0062 / $0.0119 / $0.0041 / $0.0118 |
| LangGraph agent with MCP retrieval and tracing (15 questions) | 15/15 correct on assistant review; 31/31 citations valid; 26 MCP calls; 145 spans with no content | $0.0112 |
| LLM judge over the 60 recorded answers | agrees with the developer-side review (by an AI assistant) on 58/60 (κ 0.79). All four evaluators agree on 57/60, but 54 of those are answers every evaluator rated correct. | $0.446 |
| Researcher–reviewer workflow (3 questions) | 3/3 accepted at first review, so no live revision exists | $0.0034 |
| Offline replay of everything above | 79/79 live question-runs exact; 30/30 native-to-LangGraph parity; 7/7 accounting traces exact on execution | $0 |

- **No human graded any answer.** The grades come from AI assistant reviews (including the original developer-side
  review, performed by Claude Code) and one LLM judge, which share the references and mostly the model family.
- **At top-k 5 a whole scenario usually fits in the context**, so only the top-k 1 runs separate the designs.
- **The accounting traces predate final-result snapshots:** their replay re-checks the execution, not the final
  statements.
- **No difference here is statistically significant.**

Details and the full methodology are in [docs/EVALS_OBSERVABILITY.md](docs/EVALS_OBSERVABILITY.md). The recorded
runs live outside the repository. A curated evidence pack with an offline verifier is attached to the
[v0.13.0 release](https://github.com/dlabutsky/ledger-wizard/releases/tag/v0.13.0):
[ledgerwizard-evidence-v0.13.0.zip](https://github.com/dlabutsky/ledger-wizard/releases/download/v0.13.0/ledgerwizard-evidence-v0.13.0.zip) (its SHA-256 is the separate
`ledgerwizard-evidence-v0.13.0.zip.sha256` asset).

## Limitations

- A small, synthetic, developer-written dataset; one live run per configuration; no human grades.
- Citation and evidence checks are structural: a verified quote does not prove an answer correct.
- Prompt injection is mitigated (read-only tools, code-owned decisions, bounded loops), not prevented.
- The LangGraph adapter overrides a non-public LangChain method; the retrieval setup is Windows-oriented and manual.
- Single-user, single-process persistence; no VAT, FX, accruals, PDF or OCR.

The full list is in [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE_GUIDE.md](docs/ARCHITECTURE_GUIDE.md) | diagrams of every component, in learning order, with links to the code |
| [ACCOUNTING_AGENT.md](docs/ACCOUNTING_AGENT.md) | validation rules, scenarios, traces and replay, the live baseline |
| [RETRIEVAL.md](docs/RETRIEVAL.md), [VECTOR_SEARCH_SETUP.md](docs/VECTOR_SEARCH_SETUP.md) | chunking, search, reranking, retrieval evaluation; local setup |
| [RAG.md](docs/RAG.md), [AGENTIC_RAG.md](docs/AGENTIC_RAG.md), [LANGCHAIN_LANGGRAPH.md](docs/LANGCHAIN_LANGGRAPH.md) | the three pipelines and their comparison |
| [MCP.md](docs/MCP.md), [MEMORY_HITL.md](docs/MEMORY_HITL.md), [MULTI_AGENT.md](docs/MULTI_AGENT.md) | MCP retrieval, conversation threads and review, the multi-agent workflow |
| [EVALS_OBSERVABILITY.md](docs/EVALS_OBSERVABILITY.md) | replay, parity, provenance, usage, judge, annotations, tracing, results and how to reproduce them |
| [LIMITATIONS.md](docs/LIMITATIONS.md), [CHANGELOG.md](CHANGELOG.md) | known limits; release history |

## How it was built

This is a personal learning project, developed over about ten days with Claude Code as the coding assistant. The
author set the scope, the rules in [CLAUDE.md](CLAUDE.md), every checkpoint's requirements and the review and
approval of each release. Most commits carry a `Co-Authored-By` trailer for that reason. Independent reviews by
other assistants and an independent audit shaped the later corrections.

## License

MIT ([LICENSE](LICENSE)). The FinBalance records in `data/scenarios/fb_*` remain under CC BY 4.0; see
[data/FINBALANCE_NOTICE.md](data/FINBALANCE_NOTICE.md).
