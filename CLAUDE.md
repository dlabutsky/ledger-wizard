# LedgerWizard — development rules

AI accounting and document-question-answering project (portfolio; final release v0.13.0, completed).
Architecture with diagrams: `docs/ARCHITECTURE_GUIDE.md`. Product
brief: `docs/PROJECT_BRIEF.md`. Release history: `CHANGELOG.md`. Known limits: `docs/LIMITATIONS.md`.

## Commands
- `uv run pytest -q` — all offline tests (no API calls)
- `uv run pytest -m unit --cov=ledger_wizard --cov=app --cov-branch --cov-report=term-missing --cov-fail-under=100`
  — unit tests keep 100% line and branch coverage
- `LEDGERWIZARD_SMOKE=1 uv run pytest -m smoke` — real models and a local Qdrant server (opt-in)
- `uv run ruff check .` and `uv run ruff format --check .` — lint and formatting (also in CI)
- `uv add <pkg>` / `uv add --dev <pkg>` — dependencies (Python 3.14, Windows)

## Testing rules
- Every test has exactly one marker: `unit`, `integration`, `ui` or `smoke` (enforced by `tests/marker_policy.py`;
  `--strict-markers`; `fail_under = 100`).
- `unit`: one module, in-memory fixtures (`tests/conftest.py` and the `tests/*_support.py` plugins; no test module
  imports another), boundaries mocked (model client, `anthropic.Anthropic`, Streamlit via `ui_support.patch_ui`); no
  scenario files, no `tests/expected`. Only unit tests count for coverage.
- Ordinary tests never download models, start servers or use the network (Qdrant `:memory:`, `FakeEmbedder`).
- New production code ships with unit tests keeping 100% line and branch coverage. No `pragma: no cover` or
  exclusions without explicit approval; meaningful assertions only.
- UI = `app.py` (entry point: `main()`) + `ledger_wizard/ui/` (accounting, search, rag, answers, conversation,
  multi_agent, evaluation, common): pure row builders + render functions, testable with a mocked `st`
  (`tests/ui_support.patch_ui`).

## Architecture rules
- Layers: `domain` ← `accounting` ← `agent` ← `workflow` ← `ui` ← `app.py`. No upward imports; nothing imports `ui`. `accounting/` never imports
  anthropic, streamlit or agent code. Only `agent/llm.py` imports `anthropic`.
- `app.py` and `ui/` are presentation only: no accounting math, no orchestration decisions.
- Agent tools are pure functions over (context, documents, input), framework-free.
- Retrieval defaults live only in `retrieval.search.RetrievalSettings` (pure configuration); a run's services plus
  settings are one `Retrieval`. `rag/dispatch.answer` is the single dispatch over the four pipelines; conversation
  threads stay the explicit `conversation.ask_in_thread` path.
- `retrieval/` depends only on `ingestion`/`domain`. Every search is scoped by `scenario_id` and goes through
  `require_current_index`. Fuse ranks (RRF), never raw cosine and BM25 scores. Index only `Scenario.documents`
  (never gold answers, FinBalance roles/metadata or mock responses). Never delete Qdrant collections in app code;
  the `learning_demo` collection belongs to the user.
- `rag/` may use `retrieval`, `agent.llm` (clients, `ModelClient`), `config`, `ingestion`, `telemetry`; never
  `agent.loop`, `accounting`, `workflow` or the ledger. Models receive only the question and selected evidence, as
  JSON marked untrusted. `LEDGERWIZARD_MODE` applies to the accounting agent only. RAG live calls use
  `RAG_TIMEOUT_S` (60) and `RAG_MAX_RETRIES` (0); the accounting agent keeps the SDK defaults.
- Prompts are frozen: the RAG and agentic system prompts and the reviewer prompt are not reworded unless asked
  (tests pin hashes; replays depend on byte-identical requests).
- LangChain/LangGraph appear only in `rag/langchain_model.py`, `langgraph_agentic.py`, `conversation.py` and
  `multi_agent.py`. `agentic.py` is the reference and imports none of them. The graph reuses
  `agentic.execute_search`, `validate_answer` and `finalize`; application limits live in `check_limits`, the
  recursion limit is only a backstop. LangSmith tracing stays off.
- The agentic pipelines accept only `THINKING=disabled` (`agentic.thinking_error`): they resend text and tool-use
  blocks only.
- Graph state holds only JSON-compatible values plus LangChain messages (`rag/graph_state.py`); services stay in the
  runtime context (`GraphDeps`). Checkpoints use the strict serializer (no pickle). Stateless `ask_langgraph` is the
  default and the evaluation reference.
- Conversations (`rag/conversation.py`): memory = last 4 published answered QA pairs, rendered `history_block` ≤
  3,000 characters, context only, never evidence. Every mutation names the checkpoint the user acted on and runs
  under `thread_lock` (refuse, never queue). `record_run` stores the complete candidate; a resume never calls the
  model or retrieval. Human decisions come only from the host; approval cannot make a failed candidate publishable.
  Checkpoint DBs live in `~/.ledgerwizard/memory`, never in Git.
- MCP (`mcp_retrieval/`): the server uses only `retrieval`/`ingestion`, is bound to one scenario at start-up,
  read-only, stdio only, logs to stderr, never reindexes or downloads. The client validates every result before it
  can become evidence; an MCP failure ends the run as `retrieval_failed`, never a local fallback. Never modify the
  user's Claude configuration.
- Multi-agent (`rag/multi_agent.py`): researcher = the unchanged LangGraph graph; reviewer = one model call with
  its own prompt and strict `submit_review` tool; supervisor = the pure `decide` rule, never a model. At most one
  revision; feedback is untrusted data, the question never changes; the reviewer gets no references and cannot
  override a failed citation check; only accepted terminations publish. Limits are shared by both roles. One
  `ModelClient` serves both roles.
- `telemetry.py` imports only OpenTelemetry. Tracing is off unless `telemetry.configure` installs the module-local
  provider; exporters are in-memory or local JSON lines only. Span attributes never carry prompts, questions,
  document text, outputs, keys or headers. Exporter failures must not change results.
- Evaluation: `rag/evaluation.py` (execution, recording, budgets, failure records, replay, parity) and
  `rag/evals/` (dataset, usage, metrics, annotations, judge, analysis).
  - Usage comes only from recorded exchanges; replayed usage is never incurred; never invent usage.
  - Live evaluation refuses SDK retries other than 0. An exception escaping a pipeline becomes a failed-question
    record and a fatal stop.
  - The judge runs only on explicit authorization; `invalid_response` / `provider_failure` are never negative
    verdicts.
  - Human, assistant-review (one id per assistant, never merged) and judge annotations are never mixed. A human
    approval is a `WorkflowDecision`, not a grade. Never record grades nobody gave.
  - Re-grading uses `dataset.resolve_references`. Provenance compares fact by fact; an unknown applicable fact is
    never verified and a recorded fact is never filled from current metadata.
  - Replay and parity run inside `telemetry.replaying()`.
- No user-specific absolute paths in the repo: use `Path.home()`, environment variables or relative paths.

## Accounting invariants
- Money is `Decimal`, at most 2 dp and below `MAX_AMOUNT`, never float. Balances are signed: debit positive.
- The LLM proposes (`domain.Proposal`, no status fields, `extra="forbid"`). Statuses come only from
  `accounting/validation.validate()`, recomputed from scratch; never trust an earlier result or model text.
- Only `validated` entries (+ entries a human explicitly approved) enter the provisional ledger; rejected never.
  Agent flags may only downgrade a status.
- Duplicates are judged at transaction level and go to review; reusing a document is not by itself a duplicate.
- Never invent amounts or fees to make things balance; unresolved differences stay visible. No suspense account.
- All statements are labelled PROVISIONAL and shown in the scenario's reporting currency.

## Data rules
- `data/scenarios/<name>/` = agent-visible inputs (+ `mock_run.json`). FinBalance imports:
  `data/scenarios/fb_*/finbalance_input.json` (runtime fields only, CC BY 4.0); gold in `tests/expected/finbalance/`.
- `tests/expected/*.json` = gold outcomes, read by tests only.
- `evaluation/retrieval_queries.json` is read only by `retrieval/evaluation.py` and tests.
  `evaluation/rag_questions.json` is read only by evaluation code, the read-only evaluation view and tests;
  `load_questions` gives generation only id, scenario, category and question; references are loaded after all
  generations. Never send reference fields to an answering model (the judge receives the verified reference as
  untrusted data). Do not tune prompts or retrieval on either file.
- Recorded traces, reports, replays, annotations and telemetry live in `~/.ledgerwizard` (outside Git). Never
  commit them; never modify or delete them — they are the replay baseline (7 traces, 79 live question-runs, the
  judge run). The curated public evidence pack is built outside the repository and published only as a GitHub
  Release asset (`ledgerwizard-evidence-v0.13.0.zip` and its `.sha256`), never committed.
- Synthetic documents only. Never commit `.env`, keys or real financial data.

## Cost rules
- No live API calls without explicit user authorization, per run.
- Default model: cheapest Haiku, thinking disabled, effort low; limits from `.env` (`MAX_TOKENS=2048`,
  `MAX_ITERATIONS=10`, `MAX_SUBMIT_RETRIES=2`, `TOKEN_BUDGET`). Never auto-raise limits or switch models — ask.
- `THINKING` is sent exactly as set (`agent.llm.thinking_param`): `disabled` | `adaptive` | `between_tools` (Claude
  Sonnet 5.5's thinking-off setting); unknown values are refused.
- Live runs need a one-use confirmation in the app or `--live --authorize-live-api-calls`.

## Working conventions
- Feature branch per change; merge to `main` only after approval, the full suite and the coverage gate pass; no
  force pushes; push only what is asked.
- Targeted reads and changes; no subagents unless necessary; concise reports.
- The accounting scope and the agent are frozen: do not optimize them further.
