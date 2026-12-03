# Evaluation and observability (Checkpoints 13, 13.1 and 13.2)

What Checkpoint 13 added:
- a reusable evaluation layer over the evidence recorded so far;
- versioned provenance manifests;
- reconciled usage accounting;
- local OpenTelemetry tracing;
- a read-only Streamlit view.

Checkpoint 13.1 corrected seven correctness issues:
- **F1:** usage on post-response failures;
- **F2:** provenance applicability;
- **F3:** reference integrity;
- **F4:** annotation identity;
- **F5:** replay telemetry;
- **F6:** the judge contract;
- **F7:** evaluator attribution.

Each is described in its section below and summarised under
[Checkpoint 13.1 corrections](#checkpoint-131-corrections).

Checkpoint 13.2 addressed an independent review of 13.1 (16 findings; see
[Checkpoint 13.2 corrections](#checkpoint-132-corrections)):
- the ChatGPT evidence was corrected, and the unsupported agreement statistics were removed;
- reports are durable;
- a bounded judge runner was added;
- baselines are graded with their own references;
- in-flight and refused invocations are accounted;
- replay gained a trajectory verdict;
- missing snapshots, duplicate ids and malformed files are handled;
- configured and observed SDK retries are kept apart;
- the remaining limits are documented.

It also prepares two live experiments, which are **not run** ([Proposed live experiments](#proposed-live-experiments-not-run)).

No checkpoint made a **model call**. Everything below comes from recorded artifacts, scripted clients or the
offline stand-ins.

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
| Status here | every report | **none**: no person has graded answer quality yet | mechanics only (scripted) |

The grades that exist are **AI assistant reviews**: Claude Code during development, and ChatGPT's independent 9.2
review. Each assistant is its own evaluator; they are never merged with each other or with human figures. The
CP12.2 approval is a human **workflow decision** (see [Evaluator attribution](#evaluator-attribution-f7)), not a
quality grade.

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
rag/evals/dataset.py      questions and references; reference integrity (resolve_references, GitHistory)
rag/evals/usage.py        usage and cost from recorded exchanges (authoritative source); transport facts
rag/evals/metrics.py      deterministic metrics with explicit denominators, by category
rag/evals/annotations.py  annotation format, identity fingerprints, workflow decisions, summaries, agreement
rag/evals/judge.py        optional LLM judge over the ModelClient protocol (offline tests only)
rag/evals/analysis.py     loading saved reports, failed cases, historical comparison, trade-offs
rag/evaluation.py         execution, recording, invocation budget, failure records, replay, parity (CLI unchanged)
provenance.py             versioned manifests and leaf-by-leaf comparison
telemetry.py              local OpenTelemetry provider, spans, local JSON-lines exporter
observability.py          trace summaries, review phases, `ledger-wizard-observe demo|show`
```

- **CLI:** `ledger-wizard-rag-eval run|compare|replay|parity` behave as before. `analyze LABEL=PATH ...
  [--annotations DIR] [--out FILE] [--regrade]` re-analyses saved reports with no retrieval and no model call.
- **Layering:**
  - `telemetry` is a neutral leaf module that imports only OpenTelemetry.
  - `retrieval`, `agent`, `rag`, `workflow` and `mcp_retrieval` may import it.
  - `provenance` imports nothing from the pipelines.
- **No evaluation frameworks** (no Ragas or DeepEval). The only new runtime dependency is the OpenTelemetry SDK
  (Checkpoint 13); 13.1 adds none.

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
- **Trajectory verdict (13.2):** RAG replay now reports a second verdict, kept apart from the request/result status.
  - **What it compares:** the deterministic bookkeeping behind the metrics. That is retrieval hits and ranks (Standard
    RAG), delivered context, search records (agentic), undelivered evidence, termination, and the model and tool
    counters. Timings and scores are excluded.
  - **Verdicts:** `identical`, `different` or `partially_comparable`. The last means equal on every field the
    recording has, while the recording lacks some fields. Search records are compared on the keys the recording
    has. Nothing is filled in.
  - **Historical reports:** the 31 Standard and LangGraph question-runs are `identical`. The 30 native agentic
    question-runs are `partially_comparable`: equal on every recorded field, but they predate the top-level
    `undelivered` field (9.2).
  - **Detection:** emptying the delivered context of 6 questions in a copy gives 6 `different` trajectories, while
    the request/result verdict stays 15/15 exact. This reproduces review finding F6.

## Accounting final-result snapshots (deferred finding, resolved)

- **What is stored:** new traces (format 2) store a `final_result` snapshot: assessments, eligible and posted
  entries, balances, trial balance, P&L, balance sheet, bank reconciliation and ledger status. Timings and ids are
  excluded.
- **Replay:** it compares the snapshot. Any difference makes the replay `not_reproduced`, even with identical tool
  calls (unit test plus demo B4, where a changed bank balance was detected with zero tool-call differences).
- **Historical traces (format 1):** these report `final_result: unavailable`. No snapshot is manufactured. All 7
  replay as exact on their execution, with the final result *unavailable*.
- **A format-2 trace without its snapshot (13.2):** reported as `missing`, which counts as a difference
  (`not_reproduced`), not as `unavailable`.

## Provenance manifests

- **What a manifest records** (`provenance.MANIFEST_VERSION = 2`; version 1 stays readable):
  - schema version; git commit and dirty flag; Python and package versions;
  - dataset fingerprint and question ids;
  - per-scenario document and context fingerprints;
  - prompt and tool fingerprints;
  - pipeline and generation configuration;
  - model id, generation mode and inference settings: thinking, effort, max tokens, RAG timeout and retries, and
    the **effective SDK retries** of live calls (`not_applicable` without live calls);
  - embedding and reranker names, source repositories and revisions (see *artifact revisions* below);
  - retrieval and chunking settings; agent limits; prices.
- **Where manifests are written:** evaluation reports (format 4 since 13.1) and accounting traces (format 2).
- **Recorded vs unavailable:**
  - A manifest lists what could not be recorded under `unavailable`, with a reason. One example is the
    provider-side model version: a model name does not pin one.
  - Older artifacts get a *derived* manifest built only from their own fields, marked `legacy`. Missing facts stay
    missing; current metadata is never substituted.
- **Comparison (corrected in 13.1, F2):** fact by fact. Each fact is one of four kinds:
  - **not applicable:** the current run does not use it. Examples: agent limits for Standard RAG, a reranker with
    reranking off, the dataset during a replay, SDK retries without live calls;
  - **known and equal**;
  - **known and different**;
  - **unknown on either side.**

  Before 13.1, a fact unknown *now* was skipped, which could wrongly yield *verified compatible*. Now any unknown
  applicable fact makes the result *partially verifiable* unless something differs. A fact recorded as not
  applicable but used now (e.g. a reranker added) is a difference.
  - **Results:** *verified compatible* (every applicable fact known and equal), *incompatible* (a fact differs) or
    *partially verifiable*.
  - **Compared facts now include:** model source repositories, the generation mode and the effective SDK retries.
  - **Manifest versions:** each comparison reports the recorded and current manifest versions. An unsupported
    version is never compared field by field; it is *partially verifiable*.
  - Environment facts (git, Python, packages, prices) are reported as changes, never as incompatibilities.
- **Artifact revisions (13.1):** a Hugging Face cache's `refs/main` names the cache's current snapshot. It does not
  say which files a loader opened. So a revision is recorded only when the model object reports the cache it was
  given (`cache_dir`) and that cache holds **exactly one** snapshot, the one `refs/main` names. Otherwise the
  revision is unknown, and the reason goes under `unavailable` (e.g. two snapshots cached). `refs/main` itself is
  kept as an observation (`cache_ref_main`). Provider-side model identity stays unavailable.
- **Results:**
  - All historical RAG reports and accounting traces are *partially verifiable*.
  - A fresh report made with the real cached models replays as *verified compatible* against itself (demo B2).
    With the test doubles, which report no cache, it is *partially verifiable* (revisions unknown).
  - An altered prompt fingerprint is *incompatible*.
- **Baseline reuse:** `compare --baseline` refuses an incompatible baseline manifest.

## Usage and cost accounting (deferred finding, resolved; failure boundary corrected in 13.1)

- **Authoritative source:** the recorded model exchanges (`model_calls`), not the pipeline result's own counters.
  A response that LangChain failed to convert afterwards still carries provider usage in the recording, so it is
  counted.
- **Failures at the evaluation boundary (13.1, F1):**
  - Before 13.1, an exception escaping a pipeline after a successful response discarded the question with its
    recorded exchanges. Standard RAG did this when processing a response failed.
  - Now `run_question` turns any such exception into an **explicit failed-question record**. The recorder keeps
    every exchange, and `result.failure` records the category, stage, error type, invocations and provider
    responses.
  - **Categories** (the original category is preserved):
    - `model_integration`: after a provider response;
    - `api`: the last invocation raised;
    - `invocation_limit`;
    - `unexpected`: no model exchange was involved;
    - `interrupted`: KeyboardInterrupt and the like; the running question is still written to the saved report.
  - The usage is counted, and the run stops as fatal, so `compare` stops the remaining configurations.
  - A replay compares the failure category too. A replay whose recorded response is now processed successfully
    reports *not reproduced*, never exact.
- **Per question** (`grading.per_question[*].usage`), counted at the recording boundary:
  - logical invocations;
  - provider responses, including `responses_without_usage`: a response without a usage block has *unknown* usage,
    not zero;
  - failed requests, whose usage is unknown and never invented;
  - interrupted requests, cut off in flight, e.g. by KeyboardInterrupt; they may have reached the provider (13.2);
  - refused invocations: refused by the invocation limit and never sent (13.2);
  - `usage_unknown_requests` = failed + interrupted + responses without usage;
  - post-response (conversion) failures. A refusal by the invocation limit is not one (13.2).
- **HTTP attempts:**
  - `observed_http_attempts` is always `null`: SDK retries happen inside the client, so attempts are never
    observed here.
  - `derived_transport_attempts` is one per invocation, and only when SDK retries are known to be 0, observed on
    the client or (for older reports) configured; `transport_basis` says which. It is an upper bound, because a
    request that failed before it was sent still counts. Mock runs have no transport (0).
- **Retries (13.1, 13.2):**
  - Live evaluation requires SDK retries 0. The setting the client exposes (`LiveClient.max_retries`) is recorded
    as observed *before* a client with another value is refused, with a `refused: …` stop.
  - The manifest keeps `configured_sdk_max_retries` (from the run configuration) apart from
    `observed_sdk_max_retries` (from the client, or `null` when it exposes none). Only the configured value is a
    comparability fact.
  - Older reports have only the configured value, returned as configured and never as observed.
  - The accounting agent keeps the SDK defaults: its traces record `sdk_default` as configured and the client's
    value as observed.
- **Durable reports (13.2):**
  - The report folder is created and an initial report written **before** the first model invocation. An
    unusable destination is refused with 0 calls.
  - After every question the report is rewritten atomically (temporary file, then rename). If a write fails, the
    run stops before any further invocation (`PersistenceError`).
  - **Interruptions:** the completed questions, the running question's exchanges and the questions `not_run` are
    saved, with `status` `interrupted`.
  - **Comparisons:** a comparison summary is written before the first configuration and after each one. On an
    interruption the remaining configurations are marked `not_run`.
  - A report never overwrites an earlier one (a `-1`, `-2` … suffix).
  - This covers the failures the code observes. It is not a guarantee against every process crash or storage
    failure.
- **Execution kinds:**
  - `live`: usage incurred now;
  - `mock`: a scripted stand-in, with zero usage;
  - `replay`: recorded usage of an earlier run, never counted as incurred again (`incurred_now_usd: 0.0`).
- **Reconciliation:** run totals are the sum of the per-question figures, so they always reconcile with
  `total_estimated_cost_usd`.
- **Invocation limit** (renamed in 13.1: it counts logical invocations, not HTTP attempts): enforced at the recording
  boundary. `RecordingClient` takes from an `InvocationBudget` before each call. An invocation beyond the limit is
  refused before it reaches the client and is not recorded, and the run stops as fatal. The report keeps
  `invocation_budget` (limit, used, remaining).
- **Tests (fake transports and scripted clients):**
  - success;
  - timeout and provider error (counted as failed, zero invented usage);
  - conversion failure (1,200 input tokens counted although not converted; question and run totals equal);
  - limit exhaustion (refused before sending, fatal stop);
  - the per-question pre-check;
  - replay usage not incurred;
  - 13.1: a Standard RAG failure after the response, failure categories, interrupts, retry refusal and the
    unobservable-retry case;
  - 13.2: in-flight interruption, refusal vs conversion, an unusable destination, write failures, interrupted
    comparisons, and the real SDK over a fake HTTP transport for the judge (`tests/test_judge_transport.py`).

  See `tests/test_unit_cp13.py`, `tests/test_unit_cp13_1.py`, `tests/test_unit_cp13_2.py` and
  `tests/test_unit_rag_eval.py`.

## Metrics, annotations and the judge

- **Deterministic metrics** (`metrics.grade`) are rate objects `{n, of, rate}`, so the denominator always travels
  with the number:
  - status match;
  - required sources retrieved and in the delivered context (there is no "cited source" metric);
  - verified citations: answers with all citations verified, over model answers (citation-free abstentions are in
    this denominator, with nothing to verify); structurally valid citations, over individual citations;
  - abstention (with separate denominators for answerable and unanswerable questions);
  - first-retrieval MRR;
  - **repeated searches**: exact repeats after normalising query and filter, which are not run again (over search
    requests);
  - **searches without new evidence**: executed searches whose hits were all already shown or omitted, or found
    nothing (over executed searches; 13.1);
  - **searches whose new evidence was never delivered**: pending excerpts that no later model request carried (over
    executed searches; 13.2). Before 13.2 these were counted as "without new evidence". None occur in the recorded
    runs.
  - a breakdown by category.

  The original summary keys are kept (`redundant_searches` was renamed `repeated_searches`).
- **Reference integrity (13.1, F3):** `analyze`, the Streamlit view and the demos grade a saved report only with
  the references it was graded with (`dataset.resolve_references`).
  - **`original`:** the dataset has the recorded fingerprint.
  - **`original_from_git`:** an earlier committed version has it.
  - **`original_via_recorded_commit`:** the report has no fingerprint but a clean recorded commit. Example: the 8.1
    report, commit d2c6dca.
  - **`regraded`:** only with an explicit `--regrade`; labelled as a deliberate regrading, not a reproduction.
  - **`unverifiable`:** no fingerprint and no clean commit.
  - Changed references without `--regrade` are refused.
  - Each question must keep its id, scenario and text. An unknown id, or an id reused for another question, is
    excluded, never matched by id alone.
  - `compare --baseline` uses the same resolution (13.2). The summary records `baseline_references`: verified
    (`original`), recovered from Git, or `unverifiable`. Changed references are refused, never silently regraded.
    Recovery through a recorded commit works only when the supplied dataset is the repository file.
- **Duplicate question ids (13.2)** are refused when loading a dataset or references, when grading, and before an
  evaluation, a comparison or a judge run starts.
- **Annotations** (`annotations.py`, rubric version 1):
  - **Fields:** per question correctness, completeness, evidence support and abstention. Each also accepts
    `not_recorded`, when the source review did not grade it (13.2: correctness too).
  - **Stated totals (13.2):** a set can carry `stated_totals`, the totals a review stated without per-question
    grades. They are shown as stated, never turned into rows, and never used for agreement.
  - **Evaluator types:** `human`, `assistant_review` (each assistant under its own evaluator id), `llm_judge`
    (`unspecified_reviewer` stays readable but is no longer used). Summaries and agreement never mix them.
- **Identity (13.1, F4):**
  - A set may carry the report file's SHA-256 (`report_sha256`).
  - Each annotation may carry a **candidate fingerprint**: the SHA-256 of the question id, the question text and
    the recorded answer.
  - `check_identity` and `agreement` refuse sets whose fingerprints contradict the report or each other, or that
    name different reports.
  - Duplicate question ids in a set are rejected. Annotations for ids the report does not contain are excluded.
  - Sets without fingerprints, such as the transcribed reviews, are joined by report name and question id and
    marked *partially verifiable*.
  - Judge sets carry both fingerprints.
- **Existing grades** (transcribed into `~/.ledgerwizard/rag_eval/annotations/`, outside Git; the superseded CP13
  files are kept in `annotations/superseded_cp13/`):

  | Run | Claude Code (strict, every reference detail; 15 rows) | ChatGPT (independent 9.2 review, "as asked") |
  |---|---|---|
  | Standard top-5 | 15/15 correct | – |
  | Agentic top-5 | 15/15 correct | – |
  | Standard top-1 | 11/15 correct (2 partial, 2 wrong) | 12/15 stated total; 3 named cases |
  | Agentic top-1 | 14/15 correct (1 wrong) | 14/15 stated total; 1 named case |

  - **Correction in 13.2 (review F1).** The 13.1 ChatGPT sets held 15 rows each, copied from Claude's table (14 and
    15 rows identical) with one row changed. The source records only ChatGPT's totals and four named cases. The
    copies are kept outside Git in `annotations/superseded_cp13_1/`. The active sets hold the stated totals and one
    row per named case, quoting the source:
    - `a-outstanding-si0042` (Standard top-1): correct as asked. Claude: partially correct; the one stated
      disagreement.
    - `q1-cedar-rolls` (Standard top-1): incorrect. Claude: incorrect.
    - `c-conflict-bm552` (Standard top-1) and `m1-tenant-roll0002` (Agentic top-1): "reasonable abstentions,
      caused by evidence that was never retrieved", among the unsuccessful answers. Correctness is `not_recorded`,
      and the abstention is appropriate.
  - Nothing is reconstructed from the totals. The 13.1 agreement figures (14/15, kappa 0.828; 15/15, kappa 1.0)
    were agreement by construction, and they are withdrawn. **No per-question agreement statistic between Claude
    and ChatGPT exists.** An independent annotation pass may be done later.
  - Both are **AI assistant reviews** under different interpretations of primary-question correctness, kept apart
    and never merged.
  - **No human annotations exist. Human grading of the 61 question-runs is still needed.**
- **LLM judge** (`judge.py`, rubric `judge-v3` since 13.2):
  - **Inputs:** the question, the verified reference answer, the candidate answer (status and text) and **every
    evidence excerpt delivered to the answering model**, not only the cited ones, as JSON marked untrusted. It never
    sees other evaluators' verdicts, and the answering model never sees references.
  - **Contract (13.1, F6):** a valid verdict needs a completed response (`stop_reason` `tool_use`) with exactly one
    `submit_verdict` call and schema-valid input. Three outcomes are distinguished:
    - `verdict`: a valid verdict, which may be negative;
    - `invalid_response`: truncated (`max_tokens`), another stop reason, extra or other tool calls, or malformed
      input;
    - `provider_failure`: the call raised.

    Provider usage is kept whenever a response arrived. A failed request's usage stays unknown.
  - **Consistency (13.2):** a schema-valid verdict that contradicts the candidate is an `invalid_response`. An
    answered candidate needs abstention `not_applicable`; an abstaining one needs its abstention judged. The
    explanation limit (600 characters) is stated in the rubric and the tool schema.
  - **Rubric:** factual correctness is judged against the reference, and grounding only against the delivered
    evidence. An answer can be correct yet unsupported. A `conflicting_evidence` abstention is appropriate only if
    the evidence really conflicts, and missing information is not a conflict. The summary splits verdicts by
    candidate status.
  - It is tested only with scripted responses. **No live judge has been run.**

### The judge runner (13.2)

`ledger-wizard-rag-eval judge REPORT [REPORT …]` (`rag/evals/judge_runner.py`) reuses the evaluation machinery:
recording, invocation budget, SDK-retry check, atomic persistence, reference resolution, usage accounting and the
manifest.

- **Model settings.** The judge uses the project settings (`THINKING`, `EFFORT`, prices) with an explicit `--judge-model`.
  Claude Sonnet 5.5 rejects `THINKING=disabled`; use `THINKING=between_tools`, its thinking-off setting, which
  is sent verbatim (13.4). The judge never forces a tool choice (the API default `auto`, with a strict tool).
- **Mock by default.** `MockJudgeClient` assesses nothing: correctness is `not_assessable`. Live judging needs
  `--live --authorize-live-api-calls`; without the flag it is refused before any client is built.
- **Before any invocation:**
  - every report's references are resolved; a changed dataset is refused;
  - duplicate ids are refused;
  - the output destination is created and written;
  - candidates without a recorded model answer, or whose question identity changed, are skipped with the reason.
- **Limits:**
  - one global invocation limit (`--max-calls`) and one estimated cost budget (`--max-cost`) across all reports;
  - the cost check is conservative: a character-based estimate of the request plus `--max-tokens` of output;
  - explicit model, `--timeout`, `--max-tokens`, thinking and effort; SDK retries 0, observed on the client
    before the first call;
  - nothing is retried.
- **Stops:** a provider failure, an integration failure, a refused invocation, either limit, or an interruption. An
  invalid response is recorded as a judge failure and the run continues.
- **Records:** raw requests and responses, usage and error categories per candidate, the judge's model, rubric,
  prompt and tool fingerprints, inference settings, the references' provenance and the candidate fingerprints.
  Valid verdicts become one `llm_judge` annotation set per report, with report and candidate fingerprints, so
  their identity is *verified*.

## Evaluator attribution (F7)

- **ChatGPT and Claude Code reviews** are `assistant_review` annotations, each under its own evaluator id:
  - `chatgpt (independent review, Checkpoint 9.2 addendum)`;
  - `claude-code (development reviews 8.1 and 9.1)`;
  - the 10.2 and 12.2 assessments.
- **The CP12.2 approval** was submitted by the project owner through the review interface, after ChatGPT's review
  of the captured requests, evidence, answer and citation offsets, which the user transmitted. It is now recorded
  as a **workflow decision** (`~/.ledgerwizard/rag_eval/decisions/`): approve; submitted by; basis; reason; thread,
  checkpoint and review ids. It is not a human answer-quality grade.
- ChatGPT's stated assessment of that answer is a separate assistant annotation, supported by the reason text it
  wrote.

## Agent trajectories and latency decomposition

Deterministic trajectory metrics for the four recorded live runs, recomputed offline:

| | Std k=5 | Agentic k=5 | Std k=1 | Agentic k=1 |
|---|---|---|---|---|
| Model calls / retrievals | 15 / 15 | 35 / 27 | 15 / 15 | 39 / 32 |
| Repeated searches (of search requests) | 0/15 | 0/27 | 0/15 | 0/32 |
| Searches without new evidence (of executed) | – | 9/27 | – | 6/32 |
| Searches with undelivered new evidence (of executed) | – | 0/27 | – | 0/32 |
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
  - No search was repeated exactly, but executed searches often delivered nothing new: 9 of 27 at top-k 5 and 6 of
    32 at top-k 1. Their hits had all been shown already, or nothing was found. That is a different signal from an
    exact repeat: a reformulated query can still be redundant in evidence terms. It is more frequent at top-k 5,
    where the first search already delivers most documents.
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
- **Replay (13.1, F5):**
  - Replay and parity pass the *recorded* generation mode into the pipeline, so requests and results stay
    identical. Before 13.1 their spans therefore looked like live Anthropic inference.
  - Now `telemetry.replaying()` marks every span with `ledgerwizard.execution = replay` and
    `ledgerwizard.recorded_generation`.
  - Model calls appear as `replay chat {model}` spans: INTERNAL, provider `ledgerwizard.replay`, no
    `gen_ai.operation.name`.
  - Recorded usage and cost go to `ledgerwizard.recorded_usage.*` and `ledgerwizard.recorded_est_cost_usd`; no
    `gen_ai.usage.*` appears.
  - This covers accounting replay too.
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

- **The run (13.1):** 9 traces and zero network attempts:
  - accounting, standard, agentic, LangGraph, LangGraph via MCP;
  - a conversation turn and its review decision;
  - two replays: the 10.2 LangGraph question (exact) and the a_normal accounting trace (exact).
- **Checks on the 19 replay spans:** 0 with `gen_ai.usage.*`; model spans named only `replay chat
  claude-haiku-5-5`. Across all spans: 0 with the `anthropic` provider, and 0 containing the questions' identifiers
  or document text.
- The raw JSON-lines file is saved with the outputs (`*_checkpoint-13.1_observability_spans.jsonl`).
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
- **Grades:**
  - Human annotations, AI assistant reviews (one row per evaluator, with its identity status) and judge results
    each have their own tables. When human or judge grades are missing, the view says so.
  - Human workflow decisions appear in a separate table, as decisions, not grades.
- **Warnings:**
  - reports whose references changed (unless the regrade box is ticked, which labels them *regraded*);
  - annotation sets refused for contradicting fingerprints;
  - questions excluded for identity;
  - (13.2) any malformed report, annotation, decision or span file, named in the warning and skipped. The other
    files still render.
- **Stated totals (13.2):** assistant reviews show their stated totals next to the rows they actually graded.
- **Timeline (13.2):** replayed usage is labelled `recorded_input_tokens`, apart from incurred usage.
- **Inspection:**
  - failed cases with reasons;
  - a span timeline per trace;
  - review phases (decision, human waiting, original execution).
- Accounting replay in the sidebar now reports the final-result comparison and provenance.

## Demonstrations (outputs in `~/.ledgerwizard/rag_eval`, outside Git)

Checkpoint 13.1 and 13.2 outputs have the labels `*_checkpoint-13.1_*` and `*_checkpoint-13.2_*`; earlier
outputs are kept.

- **A. Historical comparison** (`*_historical_comparison.json`). The four live configurations, recorded. References:
  `original_via_recorded_commit` for the 8.1 report, `original` for the others:

  | | Standard k=5 | Agentic k=5 | Standard k=1 | Agentic k=1 |
  |---|---|---|---|---|
  | Status match | 15/15 | 15/15 | 14/15 | 14/15 |
  | Required sources in context | 12/12 | 12/12 | 8/12 | 10/12 |
  | Model calls | 15 | 35 | 15 | 39 |
  | Input / output tokens | 37,122 / 4,902 | 80,627 / 7,743 | 20,184 / 4,156 | 78,436 / 7,996 |
  | Est. cost | $0.0062 | $0.0119 | $0.0041 | $0.0118 |
  | Mean latency | 2.9 s | 5.7 s | 2.6 s | 6.1 s |

  One run per configuration and 15 questions: no difference is claimed to be statistically significant. 13.2: the
  comparison lists ChatGPT's stated totals and named cases next to Claude's grades, and computes no agreement
  statistic between them.
- **B. Regression detection** (`*_regression_detection.json`):
  - a changed aggregate citation verdict: 14 exact, 1 `not_reproduced`;
  - a changed prompt fingerprint: `incompatible`;
  - the 8.1 report without a manifest: `partially_verifiable`, with the unverifiable facts listed;
  - a changed accounting final result with identical tool calls: `not_reproduced`;
  - a conversion failure: result usage 0, while 1,200 / 80 tokens are accounted and the run total matches.
  - 13.1, Standard RAG: an exception after the response is kept as a `model_integration` record (stage
    `after_provider_response`). Its 1,200 / 80 tokens are counted, and the invocation budget shows 1 used, 5
    remaining.
  - 13.1, changed references: refused without regrading; `regraded` with it; `original` on the real dataset;
    `original_via_recorded_commit` for the 8.1 report.
- **C. Local traces including interrupt and resume** (`*_observability_demo.json`, spans in
  `~/.ledgerwizard/telemetry`): see above.
- **D. Judge mechanics** (13.1, `*_judge_mechanics.json`): scripted verdicts for correct, partially correct,
  incorrect, appropriate abstention and a malformed verdict (→ `invalid_response`).
  - **Withdrawn in 13.2:** the agreement figures reported then (4/4 with Claude, 3/4 with ChatGPT) relied on
    scripted verdicts and on the copied ChatGPT rows. They are not measurements.
- **E. Judge runner** (13.2, `*_checkpoint-13.2_judge_runner_demo.json`, plus the mock run report
  `*_mock_judge_run.json`):
  - **Mock run over the 60 candidates of the four historical configurations:** 60 eligible, 60 invocations, 4
    annotation sets with identity *verified*. References: `original_via_recorded_commit` for the 8.1 report,
    `original` for the others. Estimated cost $0.
  - **One global budget of 20 across the 4 reports:** 15 + 5 + 0 + 0 judged, stopped "invocation limit 20 reached
    before …", 40 not run.
  - **Refusals before any call:**
    - unauthorized live run: exit 2, no live client built, nothing written;
    - unusable destination: 0 invocations;
    - SDK retries 2: refused, with the observed value recorded.
  - **Limits:**
    - invocation limit 2: 2 judged;
    - estimated cost limit $0.001: 4 judged, then stopped before the next call.
  - **Failures:**
    - a missing answer is skipped with its reason;
    - a malformed verdict is an `invalid_response` and keeps its 1,200 input tokens;
    - a provider failure stops the run as fatal, with 0 tokens (unknown) and 1 failed request;
    - an interruption keeps 1 verdict, the running exchange (marked `interrupted`) and 13 candidates not run.
  - These use the mock stand-in and scripted doubles. **They are mechanics, not judge quality.**
- **F. Review reproduction** (13.2, `*_checkpoint-13.2_review_reproduction.json`): the review's diagnostic cases
  against the corrected code; see [Checkpoint 13.2 corrections](#checkpoint-132-corrections).
- **G. Rehearsal of live experiment A in mock mode** (`rag_eval/cp13.2_rehearsal/`): the exact command with mock
  generation, LangGraph over the real stdio MCP server, real local models and tracing.
  - 15 questions, 0 API calls, all retrieval over `mcp (stdio)`, 165 local spans in 15 traces.
  - It took 92 s, mostly server start-up per question.

## Checkpoint 13.1 corrections

| | Problem in 13 | Correction | Tests |
|---|---|---|---|
| F1 | an exception after a successful response discarded the question, its exchanges and usage | explicit failed-question record (category, stage, error type); usage counted; fatal stop; invocation budget reported; live evaluation refuses SDK retries ≠ 0; transport attempts derived only from known zero retries | `test_unit_cp13_1.py` (F1) |
| F2 | a fact unknown *now* was skipped, so it could yield *verified compatible*; `refs/main` taken as the loaded revision | four-way classification; source repository, generation mode, effective SDK retries and manifest version compared; revision only from a single cached snapshot in the loader's cache | `test_unit_provenance.py`, `test_unit_cp13_1.py` (F2) |
| F3 | `analyze` matched current references to historical runs by id | `resolve_references`: recorded fingerprint, Git history or a clean recorded commit; explicit `--regrade`; identity per question | `test_unit_cp13_1.py` (F3) |
| F4 | annotations joined by report file name and question id only | report and candidate fingerprints; contradictions refused; duplicates rejected; unknown ids excluded; evaluators kept apart | `test_unit_cp13_1.py` (F4) |
| F5 | replay spans looked like live Anthropic calls with newly incurred usage | `replaying()` context: `replay chat` spans, recorded usage under `ledgerwizard.recorded_*`; requests unchanged | `test_unit_cp13_1.py` (F5), `test_unit_telemetry.py` |
| F6 | any single `submit_verdict` block counted, even in a truncated response; one failure status | complete tool-use response with exactly one call; `invalid_response` vs `provider_failure` vs verdict; usage kept; rubric separates correctness, grounding and conflict | `test_unit_cp13_1.py` (F6), `test_unit_evals.py` |
| F7 | ChatGPT's review labelled `unspecified_reviewer`; the CP12.2 approval stored as a human grade | ChatGPT is an `assistant_review` with its own id; the approval is a `WorkflowDecision`; no human grades remain | `test_unit_cp13_1.py` (F7) |

## Checkpoint 13.2 corrections

Finding ids refer to the independent review of 13.1 (`2026-12-03T14-48-47_checkpoint-13.1_independent_review.md`,
outside Git). Each status is reproduced by the review's case against the corrected code
(`*_checkpoint-13.2_review_reproduction.json`) and by focused tests (`tests/test_unit_cp13_2.py`,
`tests/test_judge_transport.py`).

| | Finding | Status in 13.2 |
|---|---|---|
| F1 | ChatGPT rows copied from Claude's; kappa not independent | corrected outside Git: stated totals + 4 named cases; 0 rows identical to Claude's; agreement figures withdrawn |
| F2 | report folder checked after all calls | destination written before any call (0 calls when unusable); atomic rewrite per question; stop on a write failure |
| F3 | no bounded live judge runner | `ledger-wizard-rag-eval judge`: mock default, authorization, global invocation and cost limits, retries 0, recording, partial saving |
| F4 | `compare --baseline` regraded with unverified references | `resolve_references` with Git history; status recorded; changed references refused; 8.1 baseline graded 15/15 with its own references |
| F5 | in-flight interruption not counted | marked `interrupted`; counted in `interrupted_requests` and `usage_unknown_requests` (fake HTTP: 2 attempts → 1 response + 1 interrupted) |
| F6 | replay did not cover metric inputs | separate trajectory verdict; 6 emptied contexts → 6 `different` while the request/result verdict stays exact |
| F7 | format-2 trace without a snapshot replayed as exact | `missing`, counted as a difference |
| F8 | duplicate ids not rejected | refused when loading, grading and starting runs |
| F9 | one malformed file blanked the view | each file is loaded on its own; the bad file is named in a warning |
| F10 | invocation-limit refusal counted as a conversion failure | excluded; refusals counted as `refused_invocations` |
| F11 | undelivered evidence counted as "no new evidence" | a separate metric; historical figures unchanged (0 such searches) |
| F12 | configured SDK retries presented as effective | `configured_sdk_max_retries` vs `observed_sdk_max_retries`; observed value recorded before a refusal |
| F13 | dirty state ignored untracked files | untracked files under the source paths make the state dirty (`untracked_source_files`) |
| F14 | documentation mismatches | corrected ("cited" metric, judge inputs, replay provider attribute now set, data rule for the read-only view, agreement) |
| F15 | an interrupted comparison wrote no summary | summary written before, during and after; remaining configurations `not_run` |
| F16 | narrower guarantees than stated | documented under Limitations below |

## Regression (Checkpoint 13.2)

- **Tests:** full offline suite 1,219 passed and 11 skipped (the smoke tests); unit coverage 100% line and branch
  (1,050 unit tests); 11/11 smoke tests with real models and Qdrant. One new integration test runs the judge
  through the real SDK over a fake HTTP transport.
- **Trajectory verdict:** 31 question-runs `identical` and 30 `partially_comparable` (native agentic: no top-level
  `undelivered` field recorded); 0 `different`.
- **Replays:**
  - 7/7 accounting traces exact;
  - 61/61 RAG question-runs exact;
  - 30/30 parity (requests equal after the documented normalization);
  - 4/4 Local vs MCP identical behaviour and requests.
- **Memory, review, concurrency and recursion:**
  - concurrent decisions: one winner per race, the others refused, never queued;
  - recursion limits 1–20 with review off and on: at most one turn record and three model calls;
  - memory block at most 1,258 characters.
- **Network:** zero network attempts in every scripted run, and zero live API calls (no judge calls).
- **OpenTelemetry demo (13.2):** 9 traces (two of them replays), with the raw JSON lines saved next to the summary
  (`*_checkpoint-13.2_observability_spans.jsonl`). The 19 replay spans have 0 `gen_ai.usage.*` attributes, and
  every replay chat span carries provider `ledgerwizard.replay`. No span carries content.

## Limitations

- **Small evidence base:** 15 questions, one live run per configuration, no run-to-run variance, no statistical
  significance.
- **Grades:**
  - No human answer-quality grades exist; the 61 question-runs need human grading.
  - The existing grades are two AI assistants' reviews under different rubrics.
  - Judge outputs are scripted, and judge quality is unmeasured.
  - Transcribed reviews carry no candidate fingerprints, so their identity is partially verifiable.
- **Historical provenance is partial:** embedding and reranker revisions, scenario fingerprints and several
  settings were not recorded before Checkpoint 13. A model name does not pin a provider-side model version.
- **Artifact revisions** are verified only from a single cached snapshot in the cache the loader was given. A
  cache holding several snapshots leaves the revision unknown.
- **Standard RAG** itself still raises when processing a response fails; the evaluation boundary turns that into
  a failure record. Outside evaluation, such as in the app, it remains an exception.
- **Transport retries inside an SDK** are not observable:
  - Evaluation requires retries 0 on clients that expose the setting. Clients that do not are recorded as
    unobservable.
  - The RAG live paths use `RAG_MAX_RETRIES` (0); the accounting agent keeps the SDK defaults.
- **Tracing scope:**
  - Telemetry is opt-in and local only. The app and CLIs do not enable it by default.
  - The GenAI conventions are Development status and may change.
  - MCP spans are host-side only: no context propagation into the server process.
- **Costs** are estimates from configured prices, not billing. They are rounded to six decimals per question, and
  run totals are sums of rounded costs, so they can differ by about $0.000001 from price × total tokens.
- **What provenance checks independently** (review F16.1):
  - In a replay, the current manifest takes the retrieval, agent, pipeline, generation and SDK-retry values from
    the recording's own configuration, so those facts are equal by construction. Accounting replay likewise takes
    the model and limits from the trace.
  - The facts checked against the current code and files are: scenario fingerprints, prompt and tool fingerprints,
    the model id and inference settings (RAG), embedding and reranker identity, and chunking.
- **A cached snapshot's identity is its directory name:** the Hugging Face commit, not a hash of the model files. A
  file changed inside that directory goes unnoticed.
- **Derived HTTP attempts are not wire-level counts.** They are an upper bound inferred from invocations and
  zero retries.
- **Missing provider usage is unknown, not zero.** It is counted in `responses_without_usage` and
  `usage_unknown_requests`.
- **Telemetry attribution follows the execution context the caller supplies.** A scripted client run with
  generation `live` outside `replaying()` would be labelled as an Anthropic call. All project replay paths use
  `replaying()`.
- **Citation denominators:** "answers with verified citations" counts citation-free abstentions in its denominator.
  Recorded usage (replays, re-analysis) is labelled as recorded and never counted as incurred.
- **Persistence** covers the failures the code observes (an unusable destination, a failed write, an
  interruption), not every possible crash or storage fault.
- **Reference recovery** through a recorded commit works for the repository's dataset file. A changed copy elsewhere
  is labelled `unverifiable`.

## Proposed live experiments (not run)

Both need explicit authorization. All figures are local estimates from the configured prices (Haiku: $0.10 per
million input tokens, $0.50 per million output tokens; `.env`).

### A. The 15 questions through LangGraph with MCP retrieval and local tracing

```
uv run ledger-wizard-rag-eval run --pipeline langgraph --retrieval mcp --trace --top-k 5 --max-calls 90 --max-cost 0.05 --live --authorize-live-api-calls
```

- **Model and settings:** `claude-haiku-5-5`, thinking disabled, effort low, `max_tokens` 2048, RAG timeout 60 s,
  SDK retries 0, observed on the client.
- **Retrieval:** hybrid with reranking, 20 candidates, top-k 5, context budget 3,000. It runs through the stdio MCP
  server, with one server and in-memory index per question and the cached local models.
- **Agent limits:** 6 model calls, 5 searches and a soft 30,000 API tokens per question. The prompts are unchanged.
- **Maximum invocations:** 90 (15 × 6).
- **Estimated cost:**
  - The recorded native agentic top-5 run (same prompts and limits) took 35 calls and 80,627 / 7,743 tokens, about
    **$0.012**.
  - The pre-check refuses a question whose worst case ($0.0097) would reach $0.05, so the run stays below about
    **$0.05** by its own estimate. The soft token budget can overshoot within one call.
- **Recording:**
  - the report goes to `~/.ledgerwizard/rag_eval/*_live_rag_eval.json`, written before the first call and after
    each question;
  - spans go to `~/.ledgerwizard/telemetry/*_eval_spans.jsonl`; their path is in the report.
- **Stops:** the call or cost limit, the first API error, a model-integration or retrieval-infrastructure failure
  (including any MCP failure; there is no local fallback), a refused SDK-retry setting, a persistence failure, or
  an interruption.
- **Afterwards, offline:** `replay` of the report (local retrieval; the Local/MCP identity was verified separately),
  and `analyze`.

### B. The judge over the 60 historical candidates

```
uv run ledger-wizard-rag-eval judge "standard-k5=$env:USERPROFILE\.ledgerwizard\rag_eval\2026-12-01T20-26-27_live_rag_eval.json" "agentic-k5=$env:USERPROFILE\.ledgerwizard\rag_eval\2026-12-01T22-08-27_normal_agentic_live_rag_eval.json" "standard-k1=$env:USERPROFILE\.ledgerwizard\rag_eval\2026-12-01T22-09-54_restricted_standard_live_rag_eval.json" "agentic-k1=$env:USERPROFILE\.ledgerwizard\rag_eval\2026-12-01T22-10-33_restricted_agentic_live_rag_eval.json" --judge-model claude-haiku-5-5 --max-calls 60 --max-cost 0.03 --max-tokens 512 --timeout 60 --live --authorize-live-api-calls
```

- **Model and settings:** `claude-haiku-5-5`, thinking disabled, effort low, `max_tokens` 512, timeout 60 s, SDK
  retries 0. Rubric `judge-v3`.
- **Candidates:** 60, all with recorded model answers. References: `original_via_recorded_commit` (8.1) or
  `original`.
- **Maximum invocations:** 60.
- **Estimated cost:** about 95,600 estimated input tokens in total (chars/3), about **$0.014** at 150 output tokens
  per verdict, at most **$0.025** at 512; the cost budget is $0.03.
- **Recording:** `~/.ledgerwizard/rag_eval/*_live_judge_run.json`, written before the first call and after each
  verdict. It holds raw requests and responses, usage, error categories and 4 `llm_judge` annotation sets with
  report and candidate fingerprints.
- **Stops:** either limit, a provider or integration failure, a refused invocation, a persistence failure, or an
  interruption. Invalid responses are recorded and the run continues.
- **What it can show:** judge-versus-assistant agreement (Claude's 60 grades; ChatGPT's 4 named cases). Neither is
  ground truth, and no human grades exist.
