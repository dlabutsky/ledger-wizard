# Evaluation and observability (Checkpoint 13)

What Checkpoint 13 added:
- a reusable evaluation layer over the evidence recorded so far;
- versioned provenance manifests;
- reconciled usage accounting;
- local OpenTelemetry tracing;
- a read-only Streamlit view.

It made **no model calls**. Everything below comes from recorded artifacts, scripted clients or the offline
stand-ins.

## Evidence base, and what counts as what

| Evidence | Count | Kind |
|---|---|---|
| RAG questions (`evaluation/rag_questions.json`) | 15 unique questions | dataset (unchanged) |
| Recorded RAG question-runs | 61 = 4 configurations × 15, plus 1 (10.2 SI-0042) | live runs, recorded; re-analysed offline |
| Accounting traces | 7 (six-run baseline + one rerun) | live runs, recorded; replayed offline |
| Native vs LangGraph parity | 30 question-runs (the two agentic reports) | offline replay of recorded responses |
| Local vs MCP retrieval | 4 questions | offline, recorded responses through both backends |
| Retrieval relevance judgments | 49 queries | dataset (unchanged) |
| CP12.2 memory/review run | 3 turns in one thread | live, recorded |

- **Question-runs vs unique questions:** the 61 question-runs cover the same 15 questions several times. They are
  repeated measurements of one small dataset, not 61 questions.
- **Offline replay vs new inference:** replay feeds recorded responses through current code. It establishes
  reproduction, not new model behaviour.
- **Originals:** no original report or trace was modified. Demonstrations that alter a result work on copies.

## Three kinds of evaluation

| | Deterministic evaluators | Human evaluation | LLM-as-a-judge |
|---|---|---|---|
| What | code over recorded results and references | a person grades against the rubric | a model grades against the same rubric |
| Measures | status, sources, citation structure, abstention, trajectory, usage, latency | correctness, completeness, evidence support, abstention | the same as human, as an estimate |
| Trust | exact, but only for what it checks | the reference grade (still one reviewer) | not ground truth; agreement with human grades must be measured |
| Status here | every report | CP12.2 decision only; the 61 runs need grading | mechanics only (scripted) |

- **Retrieval metrics vs answer quality:** these are different questions.
  - **Retrieval metrics** ask whether the right documents were found: recall at K and MRR on the 49 judged
    queries (`ledger-wizard-retrieval eval`), and required-source coverage of retrieved and delivered context for
    RAG.
  - **Answer quality** asks whether the answer is right, complete and supported. It needs annotations or a judge.
  - Good retrieval and verified citations can still come with a wrong answer: one recorded standard top-1
    aggregate is wrong with valid citations.
- **Naming:** status match is called *status match*, never "answer accuracy".
- **Citations:** a structurally valid citation does not show semantic support.

## Dataset design and denominators

- **The 15 RAG questions:** 12 answerable with expected sources and 3 where abstaining is the reference behaviour.
  The categories are natural language 4, identifier/amount 3, multi-document 3, no-answer 3, conflicting
  evidence 1 and prompt injection 1.
- **Denominators:** every rate is `{n, of}`.
  - Source coverage and MRR are over the 12 questions with expected sources; unanswerable questions are excluded.
  - Correct abstentions are over the 3 questions that expect one.
  - Unjustified abstentions are over the 11 questions where abstaining is not acceptable.
  - Citation structure is over individual citations.
  - Answer-level citation failures are over model answers.
- **Limitations:**
  - The set is small, synthetic and written by the developer.
  - Prompts and retrieval were never tuned on it.
  - The 61 question-runs are repeated measurements of 15 questions, not independent trials.

## Architecture

```
rag/evals/dataset.py      questions and references (references only after all generations)
rag/evals/usage.py        usage and cost from recorded exchanges (authoritative source)
rag/evals/metrics.py      deterministic metrics with explicit denominators, by category
rag/evals/annotations.py  human/assistant/judge annotation format, summaries, agreement (Cohen's kappa)
rag/evals/judge.py        optional LLM judge over the ModelClient protocol (offline tests only)
rag/evals/analysis.py     loading saved reports, failed cases, historical comparison, trade-offs
rag/evaluation.py         execution, recording, attempt budget, replay, parity (CLI unchanged; re-exports)
provenance.py             versioned manifests and leaf-by-leaf comparison
telemetry.py              local OpenTelemetry provider, spans, local JSON-lines exporter
observability.py          trace summaries, review phases, `ledger-wizard-observe demo|show`
```

- **CLI:** `ledger-wizard-rag-eval run|compare|replay|parity` behave as before. `analyze LABEL=PATH ...
  [--annotations DIR] [--out FILE]` re-analyses saved reports with no retrieval and no model call.
- **Layering:**
  - `telemetry` is a neutral leaf module that imports only OpenTelemetry.
  - `retrieval`, `agent`, `rag`, `workflow` and `mcp_retrieval` may import it.
  - `provenance` imports nothing from the pipelines.
- **No evaluation frameworks** (no Ragas or DeepEval). The only new runtime dependency is the OpenTelemetry SDK.

### Dependency changes (exact)

- `pyproject.toml`: `opentelemetry-sdk>=1.45.2` added; script `ledger-wizard-observe` added.
- `uv.lock`: adds `opentelemetry-sdk 1.45.2` and `opentelemetry-semantic-conventions 0.66b2`.
  `opentelemetry-api 1.45.2` was already locked as a transitive dependency. No other package changed.

## Replay and parity: citation verdicts (deferred finding, resolved)

- **What is compared:** RAG replay and parity now compare the aggregate `citation_state`, the answer-level
  `citation_problems` and every individual citation verdict.
- **Old reports:** reports saved before 8.2 have no `citation_state`. It is derived from their own saved citation
  checks (`metrics.citation_state`), never from current code. All 61 question-runs still replay as exact, and all
  30 parity question-runs as behavioural parity.
- **Restricted-agentic `c-injection`:** this answer has an empty citation list and fails only through an
  answer-level problem. Changing that verdict on a copy, with the citation list unchanged, turns the replay into
  `not_reproduced` (unit test plus demo B1).

## Accounting final-result snapshots (deferred finding, resolved)

- **What is stored:** new traces (format 2) store a `final_result` snapshot: assessments, eligible and posted
  entries, balances, trial balance, P&L, balance sheet, bank reconciliation and ledger status. Timings and ids are
  excluded.
- **Replay:** it compares the snapshot. Any difference makes the replay `not_reproduced`, even with identical tool
  calls (unit test plus demo B4, where a changed bank balance was detected with zero tool-call differences).
- **Historical traces (format 1):** these report `final_result: unavailable`. No snapshot is manufactured. All 7
  replay as exact on their execution, with the final result *unavailable*.

## Provenance manifests

- **What a manifest records** (`provenance.MANIFEST_VERSION = 1`):
  - schema version; git commit and dirty flag; Python and package versions;
  - dataset fingerprint and question ids;
  - per-scenario document and context fingerprints;
  - prompt and tool fingerprints;
  - pipeline and generation configuration;
  - model id and inference settings (thinking, effort, max tokens, RAG timeout and retries);
  - embedding and reranker names with their Hugging Face cache revisions;
  - retrieval and chunking settings; agent limits; prices.
- **Where manifests are written:** evaluation reports (format 3) and accounting traces (format 2).
- **Recorded vs unavailable:**
  - A manifest lists what could not be recorded under `unavailable`, with a reason. One example is the
    provider-side model version: a model name does not pin one.
  - Older artifacts get a *derived* manifest built only from their own fields, marked `legacy`. Missing facts stay
    missing; current metadata is never substituted.
- **Comparison:** leaf by leaf over the comparable facts. It yields one of three results:
  - **verified compatible:** every comparable fact is recorded and equal;
  - **incompatible:** a recorded fact differs;
  - **partially verifiable:** nothing differs, but some facts are not recorded.

  Environment facts (git, Python, packages, prices) are reported as changes, never as incompatibilities.
- **Results:** all historical RAG reports and accounting traces are *partially verifiable*. A fresh mock report
  against itself is *verified compatible*. An altered prompt fingerprint is *incompatible* (demo B2).
- **Baseline reuse:** `compare --baseline` refuses an incompatible baseline manifest.

## Usage and cost accounting (deferred finding, resolved)

- **Authoritative source:** the recorded model exchanges (`model_calls`), not the pipeline result's own counters.
  A response that LangChain failed to convert afterwards still carries provider usage in the recording, so it is
  counted.
- **Per question** (`grading.per_question[*].usage`):
  - logical invocations;
  - provider responses;
  - failed requests (usage unknown, never invented);
  - conversion failures;
  - transport attempts. These equal invocations because evaluation uses SDK retries 0. Retries inside an SDK are
    not observable, and the record says so (`transport_attempts_observable: false`).
- **Execution kinds:**
  - `live`: usage incurred now;
  - `mock`: a scripted stand-in, with zero usage;
  - `replay`: recorded usage of an earlier run, never counted as incurred again (`incurred_now_usd: 0.0`).
- **Reconciliation:** run totals are the sum of the per-question figures, so they always reconcile with
  `total_estimated_cost_usd`.
- **Attempt limit:** enforced at the observable boundary. `RecordingClient` takes from an `AttemptBudget` before
  each call. A call beyond the limit is refused before it is sent or recorded, and the run stops as fatal.
- **Tests (fake transports and scripted clients):**
  - success;
  - timeout and provider error (counted as failed, zero invented usage);
  - conversion failure (1,200 input tokens counted although not converted; question and run totals equal);
  - limit exhaustion (refused before sending, fatal stop);
  - the per-question pre-check;
  - replay usage not incurred.

  See `tests/test_unit_cp13.py` and `tests/test_unit_rag_eval.py`.

## Metrics, annotations and the judge

- **Deterministic metrics** (`metrics.grade`) are rate objects `{n, of, rate}`, so the denominator always travels
  with the number:
  - status match;
  - required sources retrieved, in context and cited;
  - verified citations;
  - abstention (with separate denominators for answerable and unanswerable questions);
  - first-retrieval MRR;
  - a breakdown by category.

  The original summary keys are kept.
- **Annotations** (`annotations.py`, rubric version 1):
  - **Fields:** per question correctness, completeness, evidence support and abstention. Each also accepts
    `not_recorded`, when the source review did not grade it.
  - **Evaluator types:** `human`, `assistant_review`, `unspecified_reviewer`, `llm_judge`. Summaries and agreement
    never mix them.
- **Existing grades** (transcribed into `~/.ledgerwizard/rag_eval/annotations/`, outside Git):

  | Run | Assistant review (strict) | Unspecified reviewer ("as asked", 9.2) |
  |---|---|---|
  | Standard top-5 | 15/15 correct | – |
  | Agentic top-5 | 15/15 correct | – |
  | Standard top-1 | 11/15 correct (2 partial, 2 wrong) | 12/15 |
  | Agentic top-1 | 14/15 correct (1 wrong) | 14/15 |

  - **Human annotations** exist only for CP12.2 turn 3, which the user approved with a written reason. **Human
    grading of the 61 question-runs is still needed**; the earlier grades come from assistant review.
- **LLM judge** (`judge.py`):
  - It sends the question, reference answer, candidate answer and cited excerpts as JSON marked untrusted.
  - It requires one strict `submit_verdict` tool call through the `ModelClient` protocol.
  - A malformed or missing verdict is `judge_failed`, never a negative grade.
  - It is tested only with scripted responses. **No live judge has been run.**

## Agent trajectories and latency decomposition

Deterministic trajectory metrics for the four recorded live runs, recomputed offline:

| | Std k=5 | Agentic k=5 | Std k=1 | Agentic k=1 |
|---|---|---|---|---|
| Model calls / retrievals | 15 / 15 | 35 / 27 | 15 / 15 | 39 / 32 |
| Redundant (repeated) searches | 0/15 | 0/27 | 0/15 | 0/32 |
| MRR, first retrieval (12 questions) | 1.0 | 0.875 | 1.0 | 0.75 |
| Required sources retrieved | 12/12 | 12/12 | 8/12 | 10/12 |
| Unjustified abstentions | 0/11 | 0/11 | 1/11 | 1/11 |
| Correct abstentions | 3/3 | 3/3 | 3/3 | 3/3 |
| Citations structurally valid | 29/30 | 31/31 | 24/24 | 24/24 |
| Mean latency: retrieval + generation | 0.26 + 2.64 s | 0.24 + 5.50 s | 0.26 + 2.38 s | 0.39 + 5.76 s |

- **Trajectories:**
  - The agent's first search, written by the model, ranks a required document lower than the question used as the
    query does (MRR 0.875 and 0.75 vs 1.0). This is a description, not a diagnosis.
  - At top-k 1 the extra searches recovered 2 of the 4 missing source sets.
  - No search was repeated.
  - Parity compares the full trajectory per question: every search, filter, status, hit and the delivered
    evidence.
- **Latency:**
  - Model generation dominates, at 90–96% of the recorded mean total.
  - In the offline span traces, where the models are stand-ins, cross-encoder reranking dominates retrieval time
    on CPU.
  - Human waiting time is never part of a turn's duration.

## Local OpenTelemetry tracing

- **Sources:** the OpenTelemetry Python SDK docs (TracerProvider, SimpleSpanProcessor, in-memory exporter, span
  links) and the GenAI semantic conventions (`semantic-conventions-genai`, status **Development**).
- **Provider and exporters:**
  - **Off by default.** Without `telemetry.configure(...)` every span is a no-op.
  - `configure` installs a module-local `TracerProvider`. It never touches the global provider, so other libraries
    do not emit into it, and it adds no auto-instrumentation.
  - The exporters are in-memory (tests) or a local JSON-lines file (`~/.ledgerwizard/telemetry`, or
    `LEDGERWIZARD_TELEMETRY_DIR`). There is no network exporter.
- **Spans at execution boundaries:**
  - **Agents and workflows:** `invoke_agent accounting|agentic_rag|langgraph_rag`,
    `invoke_workflow standard_rag|conversation_turn`.
  - **Model and tools:** `chat {model}` (CLIENT), `execute_tool {tool}`.
  - **Retrieval:** `retrieval` (transport local or `mcp (stdio)`), `rerank`.
  - **Validation:** `validate accounting|answer`.
  - **Review:** `human_review decision`.
- **Attributes:**
  - GenAI conventions where they apply: `gen_ai.operation.name`, `gen_ai.provider.name` (`anthropic` or
    `ledgerwizard.<mock>`), `gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.conversation.id`, `error.type`.
  - Project facts use the `ledgerwizard.` prefix.
- **Traces, spans, attributes, events and links:**
  - A trace is one operation: an accounting run, a question, a conversation turn or a review decision.
  - Spans are its timed steps, nested parent and child.
  - Attributes are the span's facts.
  - Span events are deliberately not used. Exception events carry messages that can contain content, so spans are
    started with `record_exception=False` and keep only `error.type`.
  - A span link ties a review decision to the turn it decides.
- **Privacy:**
  - Attributes hold identifiers, counts, statuses, durations, usage and cost estimates. They never hold prompts,
    questions, document text, outputs, keys or headers; an integration test checks spans for document content.
  - Full-content recordings stay in the separate local reports and traces.
  - Telemetry files stay on the machine and outside Git.
- **Failures:**
  - An exporter failure is logged by the span processor and never changes a result (unit test).
  - An exception inside a span is recorded as `error.type` and re-raised unchanged.
- **Human review:**
  - The `human_review decision` span is its own trace, linked (span link) to the paused turn's span.
  - Its attributes keep the original turn's execution time, the human waiting time and the decision's own
    execution time separate.

### Example traces (demo C: `uv run ledger-wizard-observe demo`, offline, real local models)

```
invoke_workflow conversation_turn         726.9 ms
  chat agentic-mock                         0.9
  execute_tool search_documents           211.7
    retrieval                             211.1
      rerank                              203.5
  chat agentic-mock                         1.3
  execute_tool search_documents           467.7
    retrieval                             466.9
      rerank                              456.3
  chat agentic-mock                         2.9
  execute_tool submit_answer                0.0
  validate answer                           0.1
  validate answer                           0.1
human_review decision                      23.9 ms  (linked to the turn; human waiting 34.3 ms, original 712.6 ms)
```

- **The run:** 7 traces (accounting, standard, agentic, LangGraph, LangGraph via MCP, conversation turn, review
  decision) and zero network attempts.
- **Latency:** on CPU, reranking dominates retrieval latency.
- **Reading the trees:**
  - LangGraph traces show `validate answer` twice, because `finalize` rebuilds the result after the graph's own
    acceptance check (same deterministic code, run twice).
  - The MCP trace has no `rerank` span: reranking happens in the server process, and spans are host-side only.

  `ledger-wizard-observe show FILE` prints the trees of a saved spans file.

## Streamlit: 📈 Evaluation & observability

A read-only view over saved reports and spans files. It never runs retrieval or a model.
- **Tables:**
  - run comparison and deterministic quality, with every rate shown as `n/of (%)`;
  - by-category rates;
  - provenance per report (manifest or legacy).
- **Grades:** human annotations, other reviews (assistant, unspecified) and judge results each have their own
  tables. When human or judge grades are missing, the view says so.
- **Inspection:**
  - failed cases with reasons;
  - a span timeline per trace;
  - review phases (decision, human waiting, original execution).
- Accounting replay in the sidebar now reports the final-result comparison and provenance.

## Demonstrations (outputs in `~/.ledgerwizard/rag_eval`, outside Git)

- **A. Historical comparison** (`*_checkpoint-13_historical_comparison.json`). The four live configurations,
  recorded:

  | | Standard k=5 | Agentic k=5 | Standard k=1 | Agentic k=1 |
  |---|---|---|---|---|
  | Status match | 15/15 | 15/15 | 14/15 | 14/15 |
  | Required sources in context | 12/12 | 12/12 | 8/12 | 10/12 |
  | Model calls | 15 | 35 | 15 | 39 |
  | Input / output tokens | 37,122 / 4,902 | 80,627 / 7,743 | 20,184 / 4,156 | 78,436 / 7,996 |
  | Est. cost | $0.0062 | $0.0119 | $0.0041 | $0.0118 |
  | Mean latency | 2.9 s | 5.7 s | 2.6 s | 6.1 s |

  One run per configuration and 15 questions: no difference is claimed to be statistically significant.
- **B. Regression detection** (`*_regression_detection.json`):
  - a changed aggregate citation verdict: 14 exact, 1 `not_reproduced`;
  - a changed prompt fingerprint: `incompatible`;
  - the 8.1 report without a manifest: `partially_verifiable`, with the unverifiable facts listed;
  - a changed accounting final result with identical tool calls: `not_reproduced`;
  - a conversion failure: result usage 0, while 1,200 / 80 tokens are accounted and the run total matches.
- **C. Local traces including interrupt and resume** (`*_observability_demo.json`, spans in
  `~/.ledgerwizard/telemetry`): see above.
- **D. Judge mechanics** (`*_judge_mechanics.json`):
  - Scripted verdicts: correct, partially correct, incorrect, appropriate abstention, and one malformed verdict
    (→ `judge_failed`).
  - Agreement with the assistant review on the 4 judged questions was 4/4, kappa 1.0.
  - **These are mechanics, not empirical judge results.**

## Regression (Checkpoint 13)

- **Tests:** full offline suite 1,154 passed and 11 skipped (the smoke tests); unit coverage 100% line and branch
  (986 unit tests); 11/11 smoke tests with real models and Qdrant, including the new observability smoke test.
- **Replays:**
  - 7/7 accounting traces exact;
  - 61/61 RAG question-runs exact;
  - 30/30 parity (requests equal after the documented normalization);
  - 4/4 Local vs MCP identical behaviour and requests.
- **Memory, review, concurrency and recursion:**
  - concurrent decisions: one winner per race, the others refused, never queued;
  - recursion limits 1–20 with review off and on: at most one turn record and three model calls;
  - memory block at most 1,258 characters.
- **Network:** zero network attempts in every scripted run, and zero live API calls.

## Limitations

- **Small evidence base:** 15 questions, one live run per configuration, no run-to-run variance, no statistical
  significance.
- **Grades:** human grading of the 61 question-runs is still missing (assistant review only). Judge outputs are
  scripted, and judge quality is unmeasured.
- **Historical provenance is partial:** embedding and reranker revisions, scenario fingerprints and several
  settings were not recorded before Checkpoint 13. A model name does not pin a provider-side model version.
- **Standard RAG:** an exception after a successful response, inside `ask()`, propagates instead of being reported
  as a result. The conversion-failure accounting is demonstrated with the LangGraph pipeline.
- **Transport retries inside an SDK** are not observable. Evaluation sets retries to 0, and the app's live path
  keeps SDK defaults.
- **Tracing scope:**
  - Telemetry is opt-in and local only. The app and CLIs do not enable it by default.
  - The GenAI conventions are Development status and may change.
  - MCP spans are host-side only: no context propagation into the server process.
- **Costs** are estimates from configured prices, not billing.
