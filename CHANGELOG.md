# Changelog

One entry per release. The detailed development history is in the Git history: commits, tagged merge commits and
feature branches. Costs are estimates from the configured prices. Live runs used `claude-haiku-5-5` unless stated.

## v0.13.0 — 2026-12-04: final release
The final release of the completed project: correctness fixes from the independent audit, a simpler structure, and
the public evidence pack. No new functionality; recorded requests and results are unchanged (7/7 accounting traces,
79/79 live RAG question-runs exact on replay, 30/30 native-to-LangGraph parity).
- **Correctness fixes from the independent audit:**
  - statement tables use the scenario currency;
  - the agentic pipelines refuse thinking modes they cannot resend;
  - a RAG citation quote needs at least 8 non-whitespace characters;
  - oversized amounts become validation findings;
  - a refusal ends the agentic loops;
  - stale docstrings are corrected.
- **Simpler interfaces:** `RetrievalSettings` is the one source of retrieval defaults and `Retrieval` carries a run's
  services; `rag/dispatch.answer` is the single dispatch over the four RAG pipelines.
- **Modular app:** `app.py` is a small entry point; the views live in `ledger_wizard/ui`.
- **Tests:** organized by component, with shared doubles in support modules; no test module imports another.
- **Tooling:** Ruff lint and formatting in CI.
- **Documentation:** consolidated into a reference set; an [architecture guide](docs/ARCHITECTURE_GUIDE.md) with
  diagrams; corrected evaluator attribution (the original developer-side answer review was an AI assistant's).
- **Evidence pack:** [`ledgerwizard-evidence-v0.13.0.zip`](https://github.com/dlabutsky/ledger-wizard/releases/download/v0.13.0/ledgerwizard-evidence-v0.13.0.zip) on the v0.13.0 release,
  with an offline verifier; its SHA-256 is a separate release asset.

## v0.12.0 — 2026-12-04: bounded multi-agent review
- **Workflow:** an optional researcher–reviewer workflow. The researcher is the unchanged LangGraph agent, the
  reviewer a separate model call with a strict tool, and the supervisor a deterministic rule. There is at most one
  revision, limits are shared by both roles, and nothing unaccepted is published.
- **Tooling:** evaluation-runner integration with full workflow replay; per-role spans; an offline Streamlit
  demonstration with six scripted cases.
- **Corrections:** a reviewer rubric for transparent arithmetic and completeness as asked; per-role generation
  latency; the revision instruction added to the prompt fingerprint. That change makes the earlier mock multi-agent
  report replay as `diagnostic`, by design.
- **Live:** 3 questions, 9 calls, all accepted without revision, $0.003428.

## v0.11.0 — 2026-12-03: evaluation and observability
- **Evaluation machinery:**
  - provenance manifests with fact-by-fact comparison;
  - usage and cost reconciled from recorded exchanges, with explicit failed-question records;
  - durable reports and an invocation budget;
  - reference integrity and annotation fingerprints;
  - replay of citation verdicts and a trajectory verdict;
  - final-result snapshots for new accounting traces;
  - local OpenTelemetry tracing;
  - a bounded LLM-judge runner and a read-only Streamlit view.
- **Independent reviews:** two independent reviews led to corrections. Copied grades were removed, and agreement
  figures that depended on them were withdrawn.
- **Live:**
  - the 15 questions through LangGraph with MCP retrieval and tracing (33 calls, $0.011227);
  - a Claude Sonnet 5.5 judge over the 60 recorded answers (60 verdicts, $0.445724), with `THINKING=between_tools`
    support added for it;
  - a four-evaluator comparison including two blind assistant reviews (no live calls).

## v0.10.0 — 2026-12-03: conversation threads and human review
- **Persistence:** SQLite-checkpointed LangGraph conversations with JSON-only state.
- **Memory:** a bounded memory of published answers, never treated as evidence.
- **Review and safety:** an `interrupt()` review step; per-thread locking; checkpoint-bound decisions; idempotent
  publication; one-use consent for live runs.
- **Live:** one thread, 3 questions, 6 attempts, $0.002447.

## v0.9.0 — 2026-12-02: Model Context Protocol
- **Server:** retrieval as a read-only stdio MCP server bound to one scenario.
- **Client:** it validates every result (schema, configuration, chunk identity, text at offsets) before it can
  become evidence. No local fallback.
- **Verification:** identical behaviour to local retrieval on recorded questions.

## v0.8.0 — 2026-12-02: LangChain and LangGraph
- **Pipeline:** the agentic RAG loop as an explicit `StateGraph` with `ChatAnthropic`, reusing the native search
  executor, validator and finalizer.
- **Parity:** offline native-to-LangGraph parity, 30/30.
- **Live:** 3 questions, 7 calls, $0.002425. Review fixes for malformed tool calls and request contracts.

## v0.7.0 — 2026-12-02: agentic RAG
- **Pipeline:** a model-directed search loop with hard call, search and evidence limits. Evidence is pending until a
  request carrying it succeeds, and mixed search-and-answer turns are rejected.
- **Live comparison:** Standard vs agentic at top-k 5 and 1, 89 calls, about $0.028 for the new configurations.

## v0.6.0 — 2026-12-01: Standard RAG
- **Pipeline:** one retrieval and one strict, cited generation call, with structural citation checks.
- **Evaluation:** an evaluation runner with recording, replay and revalidation.
- **Live:** 15 questions, $0.006162; 15/15 correct on AI assistant review, 29/30 citations valid.

## v0.5.0 — 2026-12-01: advanced retrieval
- **Search:** BM25 with an accounting tokenizer, hybrid reciprocal-rank fusion, ONNX cross-encoder reranking.
- **Evaluation:** a retrieval evaluation over 49 judged queries.

## v0.4.0 — 2026-11-30: live verification and replay
- **Live baseline:** six traced Haiku runs, $0.0086. Five were economically correct, and one failed safely.
- **Replay:** offline replay of the traces.
- **Fixes:** fixes and regression tests from the first live runs.

## v0.3.0 — 2026-11-29: vector search
- **Retrieval:** local BGE embeddings, Qdrant, token-aware chunking with exact offsets.
- **Index safety:** scenario-scoped search with index freshness and compatibility checks.

## v0.2.0 — 2026-11-29: FinBalance records
- **Data:** three original benchmark records imported reproducibly (CC BY 4.0), with a second bank-statement format.

## v0.1.0 — 2026-11-29: offline MVP
- **Core:** a deterministic accounting engine, a bounded tool-using agent with scripted mock mode, and a Streamlit
  app.
- **Tests:** 100% unit coverage.
