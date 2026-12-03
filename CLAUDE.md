# LedgerWizard — development instructions

AI accounting/reconciliation agent portfolio MVP. Product brief: `docs/PROJECT_BRIEF.md`.
Approved plan & progress: see "Status" below; keep this file current at each checkpoint.

## Commands
- `uv run pytest -q` — all tests (offline, no API calls)
- `uv run pytest -m unit --cov=ledger_wizard --cov=app --cov-branch --cov-report=term-missing --cov-fail-under=100`
  — unit tests must keep 100% line + branch coverage

## Testing rules
- Every test has exactly one category marker: `unit`, `integration`, `ui` or `smoke`. This is enforced at
  collection by `tests/marker_policy.py`; `--strict-markers` is on; coverage `fail_under = 100` is in pyproject.
- `smoke` = real model + real Qdrant server, skipped unless `LEDGERWIZARD_SMOKE=1`; never part of the coverage
  gate. Ordinary tests must not download models, start servers or use the network (Qdrant local mode `:memory:`
  for integration, `FakeEmbedder` from conftest for unit).
- `unit`: one module, in-memory fixtures from `tests/conftest.py`, boundaries mocked (model client,
  `anthropic.Anthropic`, `app.st`); no scenario files, no `tests/expected`. Integration/UI tests never count
  toward the coverage gate.
- New production code ships with unit tests that keep 100% line and branch coverage. No `pragma: no cover`
  or coverage exclusions without explicit approval; meaningful assertions only.
- `app.py` = pure row builders + render functions + `main()` (testable with a mocked `st`).
- `uv add <pkg>` — dependencies (Python 3.14, Windows)

## Architecture rules
- Layers: `domain` ← `accounting` ← `agent` ← `workflow` ← `app.py`. No upward imports.
- `accounting/` never imports anthropic, streamlit or agent code. Only `agent/llm.py` imports `anthropic`.
- Streamlit (`app.py`) is presentation only: no accounting math, no agent orchestration.
- Agent tools are pure functions over (context, documents, input); keep them framework-free.
- `retrieval/` depends only on `ingestion`/`domain`, never on accounting, agent or workflow. Search is always
  scoped by `scenario_id` inside `store.search_documents` / `store.load_chunks`; every retrieval mode goes through
  `require_current_index`. Never combine raw cosine and BM25 scores; fuse ranks (RRF). Index only `Scenario.documents` (payload whitelist);
  never gold answers, FinBalance roles/metadata or mock responses. Never delete Qdrant collections in app code;
  the `learning_demo` collection belongs to the user.
- `rag/` sits beside `workflow`: it may use `retrieval`, `agent.llm` (clients and the `ModelClient` protocol),
  `config` and `ingestion`, never `agent.loop`, `accounting`, `workflow` or the ledger. It sends the model only
  the question and the selected sources (JSON, marked untrusted); live generation only on an explicit user action
  (UI consent or `--live --authorize-live-api-calls`), never on a Streamlit rerun. `LEDGERWIZARD_MODE` applies to
  the accounting agent only. RAG live calls use `RAG_TIMEOUT_S` (60) / `RAG_MAX_RETRIES` (0); the agent keeps the
  SDK defaults. Keep the RAG system prompt unchanged unless asked: the live baseline replays byte for byte (a test
  pins its hash).
- LangChain/LangGraph live only in `rag/langchain_model.py`, `rag/langgraph_agentic.py` and `rag/conversation.py`
  (beside `agentic.py`, which stays the reference and never imports them). The graph reuses `agentic.execute_search`, `validate_answer` and
  `finalize`; do not duplicate their rules. Application limits are checked in `check_limits`; the recursion limit is
  only a backstop. LangSmith tracing stays off (`tracing_context(enabled=False)`, pytest `-p no:langsmith_plugin`).
  No LangSmith cloud, cross-thread store, vector memory or LLM summarization.
- Graph state (`AgentState`, `ConversationState`) holds only JSON-compatible values plus LangChain messages; convert
  at node boundaries (`rag/graph_state.py`). Runtime services stay in `GraphDeps`, never in state. Checkpoints use the
  strict serializer (`conversation.strict_serde`, no pickle). The stateless `ask_langgraph` (no checkpointer) is the
  default and the evaluation reference; stateful mode is opt-in (`conversation.ask_in_thread` / `decide_review`).
  Memory = last 4 published answered QA pairs; the rendered `history_block` (header included) is ≤ 3,000
  characters; context only, never evidence; the stand-in mock gets the history from the host (never parses request
  text). Each turn resets per-question state; `record_run` stores the complete candidate (result, events, backend,
  timings, cost + prices) and results are restored from it, never recomputed; a resume never calls the model or
  retrieval. Follow-ups check the whole binding, decisions only scenario/documents/context/state format (they use the
  thread's recorded settings). Every mutation of an existing thread names the checkpoint the user acted on and runs
  under `thread_lock` (per database file + thread, in-process, refuse-not-queue); `publish` is idempotent per turn;
  recursion recovery reads the persisted state first. A retrieval backend must serve exactly the run's retrieval
  configuration (`backend_config_error`). Human decisions come only from the host, never the model; approval cannot
  make a failed candidate publishable. Checkpoint DBs live in `~/.ledgerwizard/memory` (`LEDGERWIZARD_MEMORY_DB`),
  never in Git. Live paid calls (accounting, all RAG pipelines, stateful turns) need a one-use confirmation
  (`consent_key`/`spend_consent`; RAG keys include a fingerprint of the settings and question).
- `mcp_retrieval/` (MCP server, client, contract, CLI): the server uses only `retrieval`/`ingestion` and is bound to
  one scenario by its startup arguments (never by tool arguments); read-only; stdio only; logs to stderr; never
  reindexes a server collection or downloads models. The client validates every result (schema, scenario, filter,
  chunk identity, text at offsets) before it can become evidence; MCP failures end the run as `retrieval_failed`,
  never a fallback to local retrieval. The agent's retrieval boundary is `agentic.Search` (`local_search` default);
  agent state (evidence, budgets, citations) stays in the host. Never modify the user's Claude configuration.
- `rag/multi_agent.py` (+ `multi_agent_demos.py`): researcher = the unchanged stateless LangGraph graph (reused
  building blocks, never copied), reviewer = one model call with its own prompt and strict `submit_review` tool,
  supervisor = the pure `decide` rule (never a model). At most one revision (continues the researcher conversation;
  feedback is untrusted data in the submit_answer tool result; the question never changes). The reviewer gets no
  references or grades and cannot override a failed citation check; only accepted terminations publish, all
  candidates stay visible. Limits (`MultiAgentLimits`) are shared by both roles and rounds. One `ModelClient`
  serves both roles (recording/replay unchanged). Local retrieval only; no threads, interrupts or MCP; app demo is
  offline only.
- `telemetry.py` is a neutral leaf (imports only OpenTelemetry); any layer may import it. Tracing is off unless
  `telemetry.configure` installs the module-local provider (never the global one, no auto-instrumentation); exporters
  are in-memory or a local JSON-lines file only (`~/.ledgerwizard/telemetry`, `LEDGERWIZARD_TELEMETRY_DIR`), never a
  network/cloud exporter. Span attributes never carry prompts, questions, document text, outputs, keys or headers.
  Exporter failures must not change results. GenAI conventions (status Development) where they apply.
- Evaluation is split: `rag/evals/` (dataset, usage, metrics, annotations, judge, analysis) and `rag/evaluation.py`
  (execution, recording, `InvocationBudget`, failure records, replay, parity; CLI unchanged). Usage comes only from recorded exchanges
  (`evals/usage.py`); replay usage is never incurred; never invent usage. The LLM judge uses the `ModelClient`
  protocol and runs only on explicit authorization (one authorized live run, CP13.4); a valid verdict needs one complete
  `submit_verdict` call (`invalid_response` / `provider_failure` are never negative verdicts). Human, assistant-review
  (one evaluator id per assistant: Claude Code and ChatGPT are never merged) and judge annotations are never mixed;
  a human approval is a `WorkflowDecision`, never a grade; never record human grades nobody gave. Annotations and
  agreement must not contradict report/candidate fingerprints. Re-grading a saved report uses
  `dataset.resolve_references` (its recorded reference version, or an explicit, labelled `--regrade`).
  `provenance.py` manifests: compare fact by fact (not applicable / known equal / known different / unknown);
  an unknown applicable fact is never verified; never fill a recorded fact with current metadata; a model revision
  only from a single cached snapshot in the loader's cache; legacy artifacts get derived manifests marked `legacy`.
  Evaluation: an exception escaping a pipeline becomes a failed-question record (exchanges and usage kept, fatal
  stop); limits count logical invocations (`InvocationBudget`); live evaluation refuses SDK retries other than 0.
  Replay/parity run inside `telemetry.replaying()` (replay spans, recorded usage only); the pipelines still get the
  recorded generation mode.
- No user-specific absolute paths in the repo: use `%USERPROFILE%`/`Path.home()`, env vars, or relative paths.

## Accounting invariants
- Money is `Decimal`, max 2 dp, never float. Balances are signed: debit positive.
- The LLM proposes (`domain.Proposal`, no status fields, `extra="forbid"`). Statuses come only from
  `accounting/validation.validate()`, recomputed from scratch; never trust an earlier result or model text.
- Only `validated` entries (+ entries a human explicitly approved) enter the provisional ledger; rejected never.
- Agent flags (low confidence, issues) may only downgrade a status.
- Duplicates are judged at transaction level (same amount-bearing span, payment_ref, or
  counterparty+amount+date) and go to review; reusing a document is not by itself a duplicate.
- Never invent amounts/fees to make things balance; unresolved differences stay visible
  (e.g. bank reconciliation difference). No suspense account in the MVP.
- All statements are labelled PROVISIONAL.

## Data rules
- `data/scenarios/<name>/` = agent-visible inputs (+ `mock_run.json` for mock mode).
  FinBalance imports: `data/scenarios/fb_*/finbalance_input.json` (runtime fields only); gold in `tests/expected/finbalance/`.
- `tests/expected/*.json` = gold outcomes, read by tests only. Never load them from app/agent code.
- `evaluation/retrieval_queries.json` = retrieval relevance judgments, read only by `retrieval/evaluation.py`
  (and tests); never by retrieval, search, app or agent code. Do not tune retrieval on it.
- `evaluation/rag_questions.json` = RAG question set with acceptable statuses, reference answers and expected
  sources. Read only by the evaluation code (`rag/evaluation.py`, `rag/evals/*`, including the judge runner), by
  the read-only Evaluation & observability view in `app.py` (references via `resolve_references`, for grading saved
  reports), and by tests: `load_questions` (id, scenario, category, question) for generation; references only after
  all generations, for grading or judging. Never send reference fields to an answering model (the judge receives
  the verified reference as untrusted data); never read the file from the answering pipelines, the accounting agent
  or the app's question-answering paths. Do not tune prompts or retrieval on it.
- RAG evaluation reports, replays and the 8.1 live baseline live in `~/.ledgerwizard/rag_eval` (outside Git; never
  commit them). They hold requests and raw responses, never API keys or headers.
- Synthetic documents only. Never commit `.env`, keys, or real financial data.

## Cost rules (runtime and development)
- No live API calls without explicit user authorization.
- Default model: cheapest Haiku; thinking off/lowest effort; limits from `.env`
  (MAX_TOKENS=2048, MAX_ITERATIONS=10, MAX_SUBMIT_RETRIES=2, TOKEN_BUDGET). Never auto-raise
  limits or switch to Sonnet/Opus — ask first.
- `THINKING` is sent exactly as set (`agent.llm.thinking_param`): `disabled` (default) | `adaptive` (omitted) |
  `between_tools` (Claude Sonnet 5.5's thinking-off setting; Sonnet 5.5 rejects `disabled`); unknown values are refused.
- Development: targeted reads/changes, no subagents unless necessary, concise reports.

## Status
- Checkpoint 1 (deterministic core, scenarios, validation, tests): done.
- Checkpoint 2 (agent tools, loop, mock mode, workflow with independent revalidation): done.
  Entry point: `workflow.run_scenario(name, Settings)`; mock scripts in `data/scenarios/*/mock_run.json`.
  Live path (`agent/llm.LiveClient`) is written but has never been called.
- Checkpoint 3 offline part (Streamlit `app.py`, README, headless UI test): done.
  Live API runs: pending explicit authorization.
- Reliability checkpoint (5 review findings: ledger status, settlement dependencies, verified bank
  closing balances, chronological open items, accepted-proposal guard): done.
- Checkpoint 3.2 (unit/integration/ui markers, 100% unit line+branch coverage): done.
- Checkpoint 4 (FinBalance adapter, 3 original coverage records, FinBalance closing-balance format, import command
  `ledger-wizard-import-finbalance`): merged into main, tagged v0.2.0.
- Checkpoint 5.1 (FastEmbed bge-small-en-v1.5 + native Qdrant 1.20.2 verified): approved.
- Checkpoint 5.2 (retrieval layer `ledger_wizard/retrieval`, CLI `ledger-wizard-retrieval`, Qdrant config template
  `deploy/qdrant/config.yaml`): approved.
- Checkpoint 5.3 (Streamlit Semantic Search tab: status, explicit indexing, example queries incl. a known miss kept
  for BM25/hybrid/rerank comparison): approved.
- Checkpoint 5.4 (review fixes: monetary evidence parsing, index freshness + compatibility enforced in
  `search_documents`, unreferenced-document diagnostics, Streamlit result state, marker policy, fail_under;
  branch feature/vector-search): merged into main, tagged v0.3.0.
  Runtime files live in `%USERPROFILE%\.ledgerwizard` (not `%LOCALAPPDATA%`, which Claude Desktop virtualizes);
  start Qdrant from that `qdrant` folder. See docs/VECTOR_SEARCH_SETUP.md.
- Checkpoint 6 (live verification and replay; branch feature/live-verification-replay): approved, merged into main,
  tagged v0.4.0. Six live traces (A, B, C, 3 FinBalance) in `%USERPROFILE%\.ledgerwizard\traces` are the evaluation
  baseline: keep them, including the failed COV_PRO_Q1_0080 run. The agent is not to be optimized further.
  Known limitation: replay does not compare a stored final RunResult snapshot (deferred to the evaluation checkpoint).
  The user made one live Haiku run each of A, B and C before traces existed. Fixes from those runs:
  bank claim account codes validated at submission (`proposal [bank_balance]` error, never mapped from names),
  unknown ledger balance shown as None instead of 0, prompt and schema rules on issue semantics and entry_ids.
  Offline regressions: `tests/test_live_regressions.py`. Traces: `ledger_wizard/traces.py`, written for live runs to
  `%USERPROFILE%\.ledgerwizard\traces` (`LEDGERWIZARD_TRACE_DIR`, `RECORD_TRACES`); replay with
  `workflow.replay_trace`, CLI `ledger-wizard-replay`, or the sidebar in the app. `ReplayReport.compatibility` (inputs)
  is kept apart from `.differences` (execution); only `status == "exact"` counts as a reproduction.
  Next live runs need explicit approval.
- Repository polish (branch chore/portfolio-polish): removed the uv-init `ledger-wizard` stub, version 0.4.0, MIT
  license (FinBalance data stays CC BY 4.0), README status line and Linux/macOS paths; no logic changes.
- CI (branch ci/github-actions): `.github/workflows/tests.yml` runs `uv sync --locked`, all offline tests and the
  100% unit coverage gate on ubuntu-latest for pushes to main and PRs; README tests badge. Smoke tests stay opt-in.
- Checkpoint 7 (advanced retrieval; branch feature/advanced-retrieval): approved, merged into main, tagged v0.5.0.
  BM25 (`retrieval/lexical.py`, rank-bm25 + Lucene IDF, accounting tokenizer) over the chunks Qdrant stores
  (`store.load_chunks`, same freshness/compatibility checks via `require_current_index`); `retrieval/search.py`
  `retrieve()` = dense | bm25 | hybrid (RRF, k configurable, dedup by chunk id, component ranks/scores kept) with
  optional cross-encoder reranking (`retrieval/rerank.py`, Xenova/ms-marco-MiniLM-L-6-v2, ONNX, CPU, cached in the
  model cache, never downloaded without consent). Evaluation: `ledger-wizard-retrieval eval` (in-memory Qdrant by
  default), dataset `evaluation/retrieval_queries.json` (49 queries, 6 with no relevant document). Streamlit tab:
  method, rerank, candidate depth, top-k, RRF k, doc-type filter, six-configuration comparison.
  Review fixes (aae2467): hybrid falls back to dense when a query has no lexical terms
  (`lexical.NoSearchableTermsError`, `RetrievalResult.notes`), method-specific empty-results text, latency wording.
- Checkpoint 8 (standard RAG; branch feature/rag): approved, merged into main, tagged v0.6.0. Complete.
  `rag/pipeline.ask()` = retrieve (default hybrid + rerank, 20 candidates, top-5) → `rag/context.build_context`
  (complete chunks at their own offsets; drop a chunk only if it lies inside one included chunk; partial overlaps
  kept whole and counted twice; rough source-text budget = chars/3, whole chunks skipped) → one strict
  `submit_answer` tool call (`rag/generation.py`; mock = `ExtractiveMockClient`, deterministic, reads the request;
  live = `LiveClient`) → `rag/citations.check_citations` (structural only). Outcomes: answered,
  insufficient_evidence, conflicting_evidence, retrieval_failed, generation_failed; `decided_by` model / pipeline /
  error; `citation_state` verified / no_citations / failed / not_applicable. Streamlit tab "💬 Ask documents (RAG)".
  8.1: prompt allows simple arithmetic only on explicitly stated amounts; one live Haiku run of the 15 questions
  (15/15 correct, 29/30 citations structurally valid, ~$0.0062; report outside Git).
  8.2: whole-chunk context (F1), honest token docs (F2), evaluation methodology (F3/F5), `ledger-wizard-rag-eval`
  runner with exact/diagnostic replay and revalidation (F4; the 8.1 report replays 15/15 exact), `ModelClient` in
  `agent/llm.py` (F6), citation contract docs (F7/F8), abstention display (F9), RAG timeout/retries (F10),
  latency docs (F11).
  Replay limitation: "exact" = identical request and result, not full environment reproduction (documents outside
  the supplied sources, inference settings, SDK/model versions are recorded, not compared).
- Checkpoint 9 incl. 9.1 and 9.2 (Agentic RAG; branch feature/agentic-rag): approved, merged into main, tagged
  v0.7.0. Complete. 9.1 review fixes (mixed search+submit turns
  rejected, comparison stops globally on API errors, evaluation SDK retries 0, `compare --baseline` reuses the 8.1
  report) and one authorized live comparison (3 new configurations x 15 questions, 89 calls, ~$0.028; all replay
  exact; reports + manual review in `~/.ledgerwizard/rag_eval`, keep them). 9.2: evidence is pending until a
  following model request carrying it succeeds; otherwise reported as `undelivered` (never citable); no search runs
  once no further model call is possible; README interpretation corrected (two gradings, mixed causes of the
  agentic gain, provenance limits). No further live calls without approval. `rag/agentic.ask_agentic()`: plain loop, strict `search_documents(query, doc_type)` +
  `submit_answer`; mode/rerank/candidates/top-k fixed by the app. Limits (`AgentConfig`): 6 model calls (hard),
  5 searches (hard, parallel calls counted individually, refused without retrieval), 30,000 API tokens (soft,
  checked before each call), 3,000 estimated evidence tokens cumulative (hard on the estimate). Evidence = whole
  chunks actually shown, each once; repeated identical searches (normalized query + filter) are not retrieved
  again; limit stops are `limit_reached`, never answers. `AgenticResult` extends `RagResult` (same report format).
  Evaluation runner shared: `RunConfig.pipeline`, multi-call `ReplayClient`, extra grading metrics,
  `run_comparison` / `ledger-wizard-rag-eval compare` (standard vs agentic, top-k 5 and 1). Standard RAG unchanged
  (8.1 live report still replays 15/15 exact). Streamlit: pipeline selector + search timeline in the 💬 tab.
- Checkpoint 10 incl. 10.1, 10.2 and 10.3 (LangChain and LangGraph; branch feature/langchain-langgraph): approved,
  merged into main, tagged v0.8.0. Complete. Third RAG pipeline `langgraph` (`ask_langgraph`): `ChatAnthropic` (settings checked
  on every request; transport = project `ModelClient` for mock/replay/eval, ChatAnthropic's own client for UI live),
  LCEL chain, explicit `StateGraph` (check_limits, call_model, route_tool_calls, nudge, reject_mixed_turn,
  accept_answer, run_searches, finalize), runtime context `GraphDeps`, node events, local Mermaid/DOT views.
  `ledger-wizard-rag-eval run --pipeline langgraph`, `parity <native agentic report>` (behaviour vs request
  reproduction; 30/30 parity, requests equal after removing the `caller` echo). Deps: langchain-core 1.8.5,
  langchain-anthropic 1.7.13, langgraph 1.2.25.
  10.1 review fixes: offline SDK-transport test (`tests/test_langgraph_transport.py`, httpx2 MockTransport inside the
  SDK's DefaultHttpxClient); `invalid_tool_calls` end the run (`invalid_tool_call`, no call of that turn runs); the
  eval runner also stops on model-integration failures the recorder does not see (and counts recorded usage);
  `normalize_request` removes only `caller == {"type": "direct"}` on tool_use blocks; terms: structurally identical
  JSON payloads / equal after documented normalization / behavioural parity. `ProjectChatAnthropic` overrides the
  non-public `ChatAnthropic._create()` (version-coupled adapter).
  10.2 authorized live verification (once each; reports in `~/.ledgerwizard/rag_eval`, keep them): NW-118 (top-k 5)
  and Cedar Plaza (top-k 1) via ChatAnthropic's own SDK transport, SI-0042 (top-k 5) via the recorded eval path;
  7 attempts, 7 responses, ~$0.0024; all answers correct, all citations verified, resent `caller` accepted by the
  API; the SI-0042 report replays exact. Known gap: a conversion failure after a successful response is in the
  report total cost but not in `grade()` per-question usage (deferred to Evals and Observability).
  No further live calls without approval.
  10.3 review fixes: accounting replay exempts only the RAG-only settings (`traces.RAG_ONLY_SETTINGS`; all 7 traces
  replay exact; the 2026-11-30 healthcare rerun is documented apart from the six-run baseline); `ProjectChatAnthropic`
  refuses payload fields beyond system/messages/tools + expected options; retrieval preflight
  (`search.preflight` via `agentic.preflight_error`) before the first model call in both agentic pipelines;
  evaluation marks API, model-integration and retrieval-infrastructure stops `fatal` and `run_comparison` stops on
  them; prompt-injection wording corrected (labels do not prevent injection); `.env` mode back to mock. README is a
  concise landing page; details live in docs/ (ACCOUNTING_AGENT, RETRIEVAL, RAG, AGENTIC_RAG, LANGCHAIN_LANGGRAPH,
  EVALUATION_METHODOLOGY, LIMITATIONS). Deferred: F3 (checkpointable state; Memory/HITL), F4 (search executor split;
  MCP design), provenance, usage reconciliation, evaluation-module restructuring.
- Checkpoint 11 incl. 11.1 (MCP; branch feature/mcp): approved, merged into main, tagged v0.9.0. Complete.
  SDK `mcp` 2.3.0,
  protocol 2026-07-28 (`server/discover`), stdio. Server `ledger-wizard-mcp serve` / `python -m
  ledger_wizard.mcp_retrieval serve`: tool `search_documents(query, doc_type?) -> SearchResult` (structured),
  resources `ledgerwizard://scenario` and `ledgerwizard://retrieval/readiness`. Client `McpRetrieval` (anyio
  blocking portal, one connection per question run) plugs into `ask_langgraph(retrieval_backend=...)`; Streamlit
  LangGraph view has a Local/MCP selector. Tests: in-memory (`tests/test_unit_mcp.py`), genuine stdio with a
  fake-embedding launcher (`tests/test_mcp_stdio.py`, `tests/mcp_stdio_server.py`), real-model smoke. Local vs MCP
  on 4 recorded questions: identical behaviour and model requests. Docs: docs/MCP.md.
  11.1 review corrections: the host's `expected_config` (from its own settings; `server_parameters` launches from it)
  must match the server's scenario/config field by field, the readiness scenario must match, and tool schemas are
  compared structurally (`contract.schema_structure`) before the first model call; results also reject NaN/inf,
  invalid config values, duplicate chunks and reranking inconsistent with the expected reranker; the only recoverable
  tool error is the exact `NO_SEARCHABLE_TERMS` marker text; the server loads the embedding model only when needed
  (in-memory index, dense/hybrid), BM25 over Qdrant uses class metadata, `HF_HUB_OFFLINE` is set before model code,
  `server.missing_models` drives Streamlit MCP readiness; stdio tests prove no server process outlives failed
  discovery, timeouts or failed runs. External hosts (Claude Desktop/Code) are not verified, config examples only.
- Checkpoint 12 incl. 12.1 and 12.2 (Memory, Persistence and Human-in-the-loop; branch feature/memory-hitl):
  approved, merged into main, tagged v0.10.0. Complete. JSON-compatible graph state (`rag/graph_state.py`); `rag/conversation.py`: SQLite
  checkpointer (langgraph-checkpoint-sqlite 3.1.3, strict serializer), threads with binding, bounded memory,
  `human_review` interrupt + `publish`, typed `HumanDecision`; Streamlit stateful view (LangGraph, Memory selector);
  per-run live consent for the accounting agent (`consent_key`/`spend_consent`). Tests: `test_unit_conversation.py`,
  `test_unit_app_conversation.py`, demos A/B/C in `test_conversation_demos.py`, one smoke test. Docs:
  docs/MEMORY_HITL.md. Regression outputs (`*_checkpoint-12_*`) in `~/.ledgerwizard/rag_eval`.
  12.1 (consolidated review corrections): Open items
  keyed by AP/AR control account (separate commit); per-thread locks + checkpoint-bound follow-ups, decisions and
  deletions; idempotent publication and persisted-state recursion recovery; recorded candidate restored after pause
  and restart (backend, MCP calls, events, timings, cost); thread management without retrieval in Streamlit,
  authoritative status display, failed-attempt display, stale-click refusal; one-use consent for stateless RAG;
  backend/run configuration check (also stateless); canonical history renderer bound; mock history passed
  explicitly; host exceptions preserved across MCP cleanup. State format `ledgerwizard.conversation/2`. Outputs
  `*_checkpoint-12.1_*` in `~/.ledgerwizard/rag_eval` (incl. concurrency/recursion diagnostics; keep them).
  12.2 (authorized minimal live verification; docs only): one thread, three Haiku questions (SI-0042
  total, paid, outstanding), turns 1-2 published, turn 3 paused, restored after reopening SQLite and approved by the
  user (0 model calls, 0 searches); 3 correct answers, 8 structurally valid citations, 6 API attempts, 15,666 in /
  1,763 out tokens, ~$0.002447. Reports + dedicated DB in `~/.ledgerwizard/rag_eval` (`*_checkpoint-12.2_*`,
  `cp12.2_live/`; keep them). Caveats: answer 1 already contained the follow-up amounts; top-k 5 retrieved all five
  documents. No further live calls without approval.
- Checkpoint 13 incl. 13.1-13.4 and the final analysis (Evaluation and Observability; branch
  feature/evals-observability): approved, merged into main, tagged v0.11.0. Complete. 13-13.2: no live calls. RAG reports format 3 (manifest, prices, per-question usage, `usage`), accounting traces format 2
  (`final_result` snapshot + manifest; format 1 = final result unavailable). Replay/parity compare citation_state,
  citation_problems and every citation verdict. `ledger-wizard-rag-eval analyze`, `ledger-wizard-observe demo|show`,
  Streamlit tab "📈 Evaluation & observability" (read-only). Annotations (outside Git) in
  `~/.ledgerwizard/rag_eval/annotations`: Claude Code reviews of the 4 live configurations + 10.2/12.2, ChatGPT's
  9.2 "as asked" grades and 12.2 assessment (assistant_review, own ids); no human grades (13.1 F7). Regression: 7/7 traces exact,
  61/61 replays exact, 30/30 parity, 4/4 Local/MCP; historical provenance partially verifiable. Outputs
  `*_checkpoint-13_*` in `~/.ledgerwizard/rag_eval` and spans in `~/.ledgerwizard/telemetry` (keep them).
  Docs: docs/EVALS_OBSERVABILITY.md. Deps: opentelemetry-sdk 1.45.2 (+ semantic-conventions 0.66b2).
  13.1 (review corrections F1-F7, no new deps): report format 4 (`transport`, `invocation_budget`, failure records),
  manifest version 2, reference integrity, annotation fingerprints, replay telemetry, judge contract `judge-v2`,
  repeated vs no-new-evidence searches. Annotations re-attributed outside Git (ChatGPT = assistant_review; the CP12.2
  approval in `~/.ledgerwizard/rag_eval/decisions`; superseded files in `annotations/superseded_cp13`). Outputs
  `*_checkpoint-13.1_*` (incl. the raw spans JSONL) in `~/.ledgerwizard/rag_eval`; keep them.
  13.2 (independent review F1-F16, no new deps): ChatGPT annotations reduced to its stated totals + 4 named cases
  (copies in `annotations/superseded_cp13_1`; no Claude-vs-ChatGPT agreement statistic exists); durable reports
  (written before the first call, atomic per question, `PersistenceError` stops further calls, interrupted runs and
  comparisons keep partial results and `not_run`); `ledger-wizard-rag-eval judge` (`rag/evals/judge_runner.py`:
  mock default, live only with `--live --authorize-live-api-calls`, global invocation and estimated-cost limits,
  retries 0, rubric `judge-v3` with verdict/candidate consistency); baseline references resolved; interrupted /
  refused invocations and responses without usage counted; replay trajectory verdict (separate from exact);
  format-2 trace without snapshot = `missing` (a difference); duplicate ids refused; resilient view; undelivered
  evidence metric; manifest v3 (`configured_sdk_max_retries` vs `observed_sdk_max_retries`; untracked source files
  make Git state dirty); `run --pipeline langgraph --retrieval mcp --trace` adapter. Outputs `*_checkpoint-13.2_*`
  (incl. raw spans JSONL, review reproduction, judge runner demo, live experiment plan) and the mock rehearsal in
  `rag_eval/cp13.2_rehearsal`; keep them.
  13.3 (approved; one authorized live run): 15 questions, LangGraph + stdio MCP retrieval + local tracing, Haiku;
  33 calls, ~$0.011227; 26/26 MCP calls ok, 145 spans, 15/15 replay exact (local) and identical (MCP); pipeline mean
  4.39 s vs ~10 s wall per question (MCP start-up outside the span). 13.4 (approved; one authorized live judge run):
  Sonnet 5.5, `THINKING=between_tools` (commit 2dd3243; Sonnet 5.5 rejects `disabled`), effort medium, 60 verdicts,
  0 invalid, ~$0.445724 of the authorized $1.65. Final analysis (no live calls): blind Claude Code and ChatGPT reviews
  of the 60 candidates imported as separate `assistant_review` sets (`annotations/blind_cp13_4_*`, models unknown,
  identity verified via the mapping; originals preserved in `rag_eval/cp13_final/`); four-evaluator comparison
  (correctness unanimous 57/60; blind-vs-blind 58/60, kappa 0.765). Outputs in `rag_eval/*_checkpoint-13.3_*`,
  `*_checkpoint-13.4_*`, `cp13_final/`; keep them. Release verification: 1,222 offline tests + 100% unit coverage,
  11/11 smoke, 7/7 traces exact, 76/76 RAG replays exact, 30/30 parity, 4/4 Local/MCP, CP13.3 15/15 via MCP.
  Released as v0.11.0. No further live calls without approval.
- The accounting scope is frozen. Accounting live mode depends on `LEDGERWIZARD_MODE` (local default: mock) and a
  one-run confirmation in the sidebar.
- Deferred: accounting approval buttons, PDF ingestion, scenario CLI, upload; human grading of the recorded RAG runs
  (no human grades exist); any further live judge run (needs approval).
- Checkpoint 14 incl. 14.1 (Bounded Multi-Agent Collaboration; branch feature/multi-agent): approved, merged into
  main, tagged v0.12.0, the final functional release. Complete.
  `ask_multi_agent` (researcher + reviewer + deterministic supervisor, `MultiAgentLimits` 10 calls / 6 searches /
  40,000 tokens soft / 4,000 evidence, 4 research calls per round, 1 revision), `--pipeline multi_agent` in
  `ledger-wizard-rag-eval` (recording, budget, replay unchanged), Streamlit fourth pipeline option (offline demo,
  six scripted demonstrations). No live calls; a 3-question live check is prepared in docs/MULTI_AGENT.md (needs
  authorization). This is the final functional checkpoint.
  14.1 (corrections + authorized live check, once): F1 multi-agent replay compares the workflow record (candidates,
  reviews, handoffs, publication, route, limits, per-role usage; timing excluded); F2 reviewer rules (transparent
  arithmetic, completeness as asked); F3 generation latency over both roles (per role; wall clock separate), revision
  instruction in the prompt fingerprint (the CP14 mock report now replays diagnostic/incompatible, by design);
  F4 scripted acceptance demo answers EUR 800.00. Live: 3 questions, 9 calls, 21,866/2,483 tokens, ~$0.003428, all
  accepted without revision, replay 3/3 exact. Outputs in `~/.ledgerwizard/rag_eval/cp14.1/` and the report
  `2026-12-03T22-33-03_live_rag_eval.json` (keep them). No further live calls without approval.
