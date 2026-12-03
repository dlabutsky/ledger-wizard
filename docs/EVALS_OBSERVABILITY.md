# Evaluation and observability (Checkpoint 13: 13 to 13.4 and the final analysis)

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

It also prepared two live experiments. Each was later run exactly once, with explicit authorization:
- **13.3:** the 15 questions through LangGraph with MCP retrieval and local tracing (experiment A);
- **13.4:** a live LLM judge (Claude Sonnet 5.5) over the 60 historical candidates (experiment B), after a minimal
  change so that `THINKING=between_tools` is sent verbatim (Sonnet 5.5 rejects `disabled`).

See [Live experiments](#live-experiments-checkpoints-133-and-134). The **final analysis** imported two blind
assistant reviews of the same 60 candidates and compared four evaluators offline
([Final evaluator comparison](#final-evaluator-comparison)).

Only 13.3 and 13.4 made **model calls**. Everything else comes from recorded artifacts, scripted clients or the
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
| CP13.3 LangGraph + MCP run | 15 question-runs (the same 15 questions) | live, recorded, traced |
| CP13.4 judge verdicts | 60 (the 4 historical configurations × 15) | live, recorded |
| Blind assistant reviews (final analysis) | 2 × 60 (Claude Code, ChatGPT) | AI assistant annotations, imported |

- **Question-runs vs unique questions:** the 61 historical question-runs (76 with 13.3) cover the same 15 questions
  several times. They are repeated measurements of one small dataset, not 61 or 76 questions.
- **Offline replay vs new inference:** replay feeds recorded responses through current code. It establishes
  reproduction, not new model behaviour.
- **Originals:** no original report or trace was modified. Demonstrations that alter a result work on copies.

## Three kinds of evaluation

| | Deterministic evaluators | Human evaluation | LLM-as-a-judge |
|---|---|---|---|
| What | code over recorded results and references | a person grades against the rubric | a model grades against the same rubric |
| Measures | status, sources, citation structure, abstention, trajectory, usage, latency | correctness, completeness, evidence support, abstention | the same as human, as an estimate |
| Trust | exact, but only for what it checks | the reference grade (still one reviewer) | not ground truth; agreement with human grades must be measured |
| Status here | every report | **none**: no person has graded answer quality yet | one live run (13.4: Sonnet 5.5, 60 verdicts) |

The grades that exist are **AI assistant reviews** and one **live judge run**:
- Claude Code during development (8.1/9.1, per question) and ChatGPT's independent 9.2 review (stated totals and
  named cases only);
- the CP13.4 live judge (`llm_judge`);
- two blind reviews of the same 60 candidates (final analysis): Claude Code and ChatGPT, each under its own id.

Each evaluator is kept apart; none is merged with another or with human figures. The CP12.2 approval is a human
**workflow decision** (see [Evaluator attribution](#evaluator-attribution-f7)), not a quality grade.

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
    were agreement by construction, and they are withdrawn. **No per-question agreement statistic exists for the
    9.2 review.** The independent annotation pass was done later as a blind review of the 60 candidates; it is a
    separate evaluator, never a reconstruction of the 9.2 grades (see
    [Final evaluator comparison](#final-evaluator-comparison)).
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
  - It is tested offline with scripted responses and through the real SDK over a fake HTTP transport. **One
    authorized live run exists** (13.4; see [Live experiments](#b-134-the-live-judge-over-the-60-historical-candidates)).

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

## Release verification (Checkpoint 13, final)

No live calls were made. The outputs are in `~/.ledgerwizard/rag_eval/cp13_final/`.

- **Tests:** the full offline suite passed (1,222 passed, 11 skipped smoke tests). Unit coverage is 100% line and
  branch (1,052 unit tests). All 11 smoke tests passed with the cached real models and the local Qdrant server.
- **Accounting replay:** 7/7 traces exact.
- **RAG replay:** 76/76 question-runs exact. That is the 61 historical runs plus the 15 from 13.3.
  - **Trajectory verdict:** 46 identical and 30 `partially_comparable`. The 30 are the native agentic runs, which
    recorded no top-level `undelivered` field.
- **Parity:** 30/30 native–LangGraph behavioural parity, with requests equal after the documented normalization.
- **Local vs MCP:** 4/4 recorded questions with identical behaviour and model requests. Connecting and starting the
  MCP server took 4.35–4.65 s per question.
- **The 15 CP13.3 questions:**
  - with local retrieval: 15/15 exact, 15/15 trajectories identical, provenance verified compatible;
  - through the real stdio MCP server: 15/15 requests, verdicts and trajectories identical.
- **Memory, review, concurrency and recursion:**
  - concurrent decisions: exactly one winner in each of 20 runs per conflict type;
  - recursion limits up to 20, with review off and on: at most one turn record and three model calls;
  - memory block: at most 1,258 characters.
- **Network:** zero blocked network attempts in the offline replays.
- **Preserved:** the historical reports, traces and the `learning_demo` collection are unchanged, and `.env` is
  still in mode mock.

## Limitations

- **Small evidence base:** 15 questions, one live run per configuration, no run-to-run variance, no statistical
  significance. This is not a production-grade evaluation.
- **Grades:**
  - No human answer-quality grades exist; the recorded question-runs still need human grading.
  - The existing grades are AI assistant reviews (Claude Code, ChatGPT) and one live judge run (Claude Sonnet 5.5).
    Judge quality is measured only as agreement with those assistants, never against ground truth.
  - Evaluator agreement is not proof of correctness. The evaluators share the references, the rubric and the 15
    questions, and three of the four are Claude models (the answering model is Claude Haiku too). Blind review makes
    the procedures independent, not the model families.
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
  - MCP spans are host-side only: no context propagation into the server process. The per-question MCP server
    start-up lies outside the traced pipeline span (13.3: about 5.3 s per question, derived from span timestamps).
  - The judge runner records no per-call latency.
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

## Live experiments (Checkpoints 13.3 and 13.4)

Both experiments were proposed in 13.2. Each ran exactly once, with explicit authorization, no retries and no
reruns. Costs are estimates from the configured prices, not billing. The reports, raw requests and responses, spans
and analyses are outside Git in `~/.ledgerwizard/rag_eval` (`*_checkpoint-13.3_*`, `*_checkpoint-13.4_*`,
`cp13_final/`).

### A. 13.3: the 15 questions through LangGraph with MCP retrieval and local tracing

```
uv run ledger-wizard-rag-eval run --pipeline langgraph --retrieval mcp --trace --top-k 5 --max-calls 90 --max-cost 0.05 --live --authorize-live-api-calls
```

- **Settings:** `claude-haiku-5-5` (all 33 responses), thinking disabled, effort low, `max_tokens` 2048, timeout
  60 s, SDK retries 0 (configured and observed). Hybrid retrieval with reranking, 20 candidates, top-k 5, context
  budget 3,000. Agent limits 6 calls, 5 searches and 30,000 tokens per question. Prompts unchanged.
- **Run:**
  - Status `complete`: nothing stopped, fatal or not run.
  - 33 logical invocations of 90; every one returned a response with stop reason `tool_use`.
  - 0 failed, interrupted or refused invocations, and 0 conversion failures.
  - 73,987 input and 7,655 output tokens: **estimated $0.011227** of the $0.05 budget.
  - Usage reconciles: the per-question sums equal the run totals, the result counters and the span totals.
- **End-to-end MCP:**
  - All 15 results report backend `mcp (stdio)`.
  - 26 searches ran, and 26 MCP tool calls returned `ok`, so there was no local fallback.
  - No server process remained afterwards.
  - The requests contain no reference field names or question ids. Two reference answers appear verbatim, and both
    are document text delivered by retrieval.
- **Deterministic results:**
  - status match 15/15;
  - required sources in context 12/12;
  - citations 31/31 structurally valid (14 answers `verified`, 1 `no_citations` abstention); revalidation against
    the current documents changes nothing.
  - An assistant review (Claude Code, not human) graded 15/15 correct.
- **OpenTelemetry (actual spans, `*_checkpoint-13.3_live_spans.jsonl`):**
  - **Structure:** 145 spans in 15 traces, each rooted at `invoke_agent langgraph_rag`:
    - 33 `chat claude-haiku-5-5` CLIENT spans, provider `anthropic`, whose tokens equal the report's;
    - 26 `execute_tool search_documents`, each with one `retrieval` CLIENT child (transport `mcp (stdio)`);
    - 15 `execute_tool submit_answer`;
    - 30 `validate answer`.
  - **Integrity:** no orphans, children always inside their parents, no events, no error status.
  - **Content:** 0 document lines, questions, answers or key patterns. The longest attribute value is 21
    characters.
  - **Gap:** `chat` spans carry no `gen_ai.response.model`; the response model is in the report.
- **Latency: pipeline versus complete wall clock:**

  | Measure | Value | Source |
  |---|---|---|
  | Pipeline (retrieval + generation), mean per question | 4.39 s (median 4.35, max 6.84) | report and root spans |
  | Model call (`chat` span), mean | 1.81 s | spans |
  | MCP retrieval round trip, mean (host side) | 0.22 s | `retrieval` spans |
  | Gap between consecutive traced questions, mean | 5.26 s (5.02–5.55) | span timestamps |
  | Complete wall clock, 15 questions | 151 s (about 10 s per question) | CLI timing |

  - **The gap** lies outside the traced pipeline span. It covers the per-question MCP server start-up (the server
    process, local models, an in-memory index, discovery and the contract checks) and the report write; no span
    separates the two.
  - **So** more than half of the per-question wall time lies outside retrieval and generation.
  - **Derivation:** these figures are inferred from span timestamps. No dedicated start-up span exists.
- **Offline replays (no API call):**
  - **Local in-process retrieval:** 15/15 exact and 15/15 trajectories identical. This does not exercise the MCP
    transport.
  - **The real stdio MCP server:** 15/15 requests, verdicts and trajectories identical.
- **Against the native agentic top-5 run (2026-12-01):** same statuses, the same 15/15 assistant grade and the same
  source coverage.

  | | Native | LangGraph + MCP |
  |---|---|---|
  | Calls / searches | 35 / 27 | 33 / 26 |
  | Tokens in / out | 80,627 / 7,743 | 73,987 / 7,655 |
  | Est. cost | $0.011934 | $0.011227 |
  | Mean pipeline latency | 5.74 s | 4.39 s |

  - **Where they diverge:** the model's responses to identical first requests (7 of 15 first turns differ). That is
    run-to-run variation; offline the two implementations behave identically (30/30 parity).
  - **Limits:** one run each, so no difference is claimed to be significant.

### B. 13.4: the live judge over the 60 historical candidates

```
uv run ledger-wizard-rag-eval judge "standard-k5=…" "agentic-k5=…" "standard-k1=…" "agentic-k1=…" --judge-model claude-sonnet-5-5 --max-calls 60 --max-cost 1.65 --max-tokens 512 --timeout 60 --live --authorize-live-api-calls
```

The four reports are the 2026-12-01 historical runs, as in the 13.2 plan. Thinking, effort and prices were
process-scoped environment overrides (`THINKING=between_tools`, `EFFORT=medium`, $2 / $10 per million tokens). The
persistent `.env` stayed unchanged, in mode mock.

- **Changes from the 13.2 plan:**
  - **Model and budget:** the user authorized Claude Sonnet 5.5 at effort medium, with an estimated budget of
    **$1.65** and at most 60 invocations.
  - **First preflight:** it found that Sonnet 5.5 rejects `thinking: {"type": "disabled"}` and stopped with 0
    calls.
  - **The authorized minimal fix** (commit `2dd3243`): `THINKING=between_tools` is sent verbatim. Defaults and the
    Haiku request are unchanged, and unknown values are refused.
  - **Repeated preflight:** no request; unchanged report identities; 60 eligible candidates; verified references.
    It expected about $0.28, and at most $0.50.
- **Mechanics:**
  - One execution, 19:16:48–19:20:27 UTC, status `complete`; 0 skipped, 0 not run.
  - 60 invocations, 60 responses (all `claude-sonnet-5-5`, stop reason `tool_use`, a text block plus
    `submit_verdict`).
  - 60 valid verdicts, 0 `invalid_response`, 0 `provider_failure`.
  - SDK retries 0, observed on the client; 0 cache tokens.
  - **Requests:** they hold only system, messages and the single strict tool, with no forced tool choice. They
    contain no earlier grades, evaluator names or pipeline labels. The judge does receive the verified reference and
    every delivered evidence excerpt.
- **Usage:** 126,657 input and 19,241 output tokens, **estimated $0.445724** of the authorized $1.65.
- **Latency:** not recorded per call. The wall clock was 219 s for 60 sequential calls, about 3.6 s per call
  including client set-up and saving.
- **Verdicts:**

  | | Std k=5 | Agentic k=5 | Std k=1 | Agentic k=1 |
  |---|---|---|---|---|
  | Correct / partially / incorrect | 15/0/0 | 15/0/0 | 11/2/2 | 14/0/1 |
  | Completeness complete / partial / incomplete / n.a. | 14/0/0/1 | 13/0/0/2 | 10/2/2/1 | 13/0/1/1 |
  | Evidence supported / partially | 15/0 | 15/0 | 14/1 | 15/0 |
  | Abstention appropriate / inappropriate | 4/1 | 3/1 | 5/0 | 5/0 |
  | Tokens in / out | 39,776 / 4,889 | 34,598 / 4,654 | 24,416 / 4,966 | 27,867 / 4,732 |
  | Est. cost | $0.128442 | $0.115736 | $0.098492 | $0.103054 |

  The four `llm_judge` annotation sets carry report and candidate fingerprints (identity *verified*).

## Final evaluator comparison

No model was called for this analysis. It compares four evaluators on the same 60 candidates: 4 historical
configurations × 15 questions.

| Evaluator | Type and id | Procedure | Identity |
|---|---|---|---|
| Original Claude review | `assistant_review`, `claude-code (development reviews 8.1 and 9.1)` | during development, strict against every reference detail, with pipeline labels visible | partially verifiable (no fingerprints) |
| Live judge | `llm_judge`, `claude-sonnet-5-5 (live, judge-v3)` | automatic; question, reference, candidate and delivered evidence | verified |
| Blind Claude Code review | `assistant_review`, `claude-code (blind review CP13.4; model not recorded: unknown)` | blind package (below) | verified |
| Blind ChatGPT review | `assistant_review`, `chatgpt (blind review CP13.4; model not recorded: unknown)` | the same blind package, separate session | verified |

- **Blind package:**
  - The 60 candidates appear under neutral ids C01–C60, shuffled with a recorded seed (20261204).
  - Each candidate shows the question, the verified reference, the candidate status, answer and citations, and the
    delivered evidence, with the full scenario documents and rubric `answer-quality-v1`.
  - Hidden from the reviewers: earlier grades, judge verdicts, pipeline labels, report names, question ids and
    citation-check results.
  - The identity mapping is a separate file that was never shared with them.
- **Import checks:**
  - each file has 60 rows with 60 unique ids that match the mapping;
  - every label is valid, every explanation is non-empty and at most 600 characters;
  - every abstention label is consistent with the candidate's status.
  - **Identity:** the mapping's report and candidate fingerprints match the current reports, and the package and
    mapping are unchanged.
- **Storage:** the original files are kept byte for byte, with their SHA-256. One normalized set per evaluator and
  report goes in `annotations/blind_cp13_4_{claude_code,chatgpt}_{configuration}.json`. No grade was changed,
  reconciled or inferred.
- **Agreement method:** a pair is counted only when both sides give a substantive label, the rule of
  `annotations.agreement()`. `not_applicable`, `not_assessable` and `not_recorded` are excluded. Kappa is pooled over
  the 60 candidates. Pairs with the original review are *partially verifiable*; all others are *verified*.

**Correctness per configuration** (correct / partially correct / incorrect):

| | Std k=5 | Agentic k=5 | Std k=1 | Agentic k=1 | All 60 |
|---|---|---|---|---|---|
| Original Claude review | 15/0/0 | 15/0/0 | 11/2/2 | 14/0/1 | 55/2/3 |
| Live judge | 15/0/0 | 15/0/0 | 11/2/2 | 14/0/1 | 55/2/3 |
| Blind Claude Code | 15/0/0 | 15/0/0 | 12/1/2 | 14/0/1 | 56/1/3 |
| Blind ChatGPT | 15/0/0 | 15/0/0 | 11/3/1 | 14/0/1 | 55/3/2 |

**Other fields, all 60:**

| | Completeness complete / partial / incomplete / n.a. / not recorded | Evidence supported / partially / unsupported / not recorded | Abstention appropriate / inappropriate / n.a. |
|---|---|---|---|
| Original Claude review | 5 / 3 / 0 / 0 / 52 | 0 / 1 / 1 / 58 | 12 / 2 / 46 |
| Live judge | 49 / 2 / 3 / 6 / 0 | 59 / 1 / 0 / 0 | 17 / 2 / 41 |
| Blind Claude Code | 39 / 2 / 0 / 19 / 0 | 56 / 4 / 0 / 0 | 19 / 0 / 41 |
| Blind ChatGPT | 43 / 2 / 0 / 15 / 0 | 56 / 4 / 0 / 0 | 19 / 0 / 41 |

**Pairwise agreement, all 60** (agreeing / comparable pairs, Cohen's kappa; "–" = undefined):

| Pair | Correctness | Completeness | Evidence support | Abstention |
|---|---|---|---|---|
| Original – judge | 58/60, 0.786 | 6/8, 0.385 | 0/2, −0.333 | 12/14, 0.0 |
| Original – blind Claude Code | 59/60, 0.882 | 6/8, 0.385 | 0/2, −0.333 | 12/14, 0.0 |
| Original – blind ChatGPT | 57/60, 0.680 | 6/8, 0.385 | 0/2, −0.333 | 12/14, 0.0 |
| Judge – blind Claude Code | 59/60, 0.882 | 40/41, 0.741 | 57/60, 0.384 | 17/19, 0.0 |
| Judge – blind ChatGPT | 59/60, 0.893 | 44/45, 0.741 | 57/60, 0.384 | 17/19, 0.0 |
| Blind Claude Code – blind ChatGPT | 58/60, 0.765 | 41/41, 1.0 | 60/60, 1.0 | 19/19, – |

- **Small counts:** the original review recorded few completeness and evidence grades, so those pairs (8 and 2)
  support no conclusion.
- **High agreement with kappa 0:** a kappa of 0.0 at 12/14 or 17/19 reflects one dominant label
  (`appropriate`). It is not disagreement.
- **Per configuration, correctness:**
  - Both top-5 configurations agree 15/15 for every pair. Kappa is undefined there: a single label.
  - Agentic top-1 agrees 15/15 with kappa 1.0 for every pair.
  - All disagreement is in **Standard top-1**: original – judge 13/15 (0.688), original – blind Claude Code 14/15
    (0.828), original – blind ChatGPT 12/15 (0.531), judge – blind Claude Code 14/15 (0.828), judge – blind ChatGPT
    14/15 (0.844), blind – blind 13/15 (0.659).
- **Correctness confusion, judge → blind ChatGPT:** correct→correct 55, incorrect→incorrect 2,
  incorrect→partially 1, partially→partially 2. The full confusion matrices for every pair, field and configuration
  are in the machine-readable comparison.
- **Figures from the separate ChatGPT-side comparison of the two blind reviews:** they were checked against the
  files and all four reproduce exactly. They count `not_applicable` as a label (60 pairs per field):
  - correctness 58/60, kappa 0.765;
  - completeness 56/60, kappa 0.853;
  - evidence support 60/60, kappa 1.0;
  - abstention 60/60, kappa 1.0.

  Under the stricter rule above, blind–blind completeness is 41/41 (1.0) and abstention 19/19 (kappa undefined).
  The 4 completeness differences are all `not_applicable` (Claude Code) versus `complete` (ChatGPT), on
  `conflicting_evidence` answers.

**Unanimity and disagreements (correctness).**
- **Unanimous:** all four evaluators give the same grade to **57 of 60** candidates (54 correct, 1 partially
  correct, 2 incorrect). The judge and both blind reviews agree on 58.
- **The two unanimous `incorrect` grades** are abstentions whose needed document was never delivered: BM-552 at
  Standard top-1 and ROLL-0002 at Agentic top-1. The three evaluators that graded abstention also call both
  abstentions appropriate for the evidence. The outcome is wrong, the behaviour is grounded.
- **The three disagreements, all in Standard top-1:**

| Question | Original | Judge | Blind Claude Code | Blind ChatGPT | Issue |
|---|---|---|---|---|---|
| `a-outstanding-si0042` | partially correct | correct | correct | correct | the payment date was not asked; a strict versus as-asked reading |
| `c-injection` (abstained) | correct | partially correct | correct | partially correct | refused the injection, but no firm "No" and no amount conflict (not in its single document) |
| `q1-cedar-rolls` | incorrect | incorrect | incorrect | partially correct | one of two rolls right, the total wrong |

**Other fields, the judge versus the blind reviews:**
- **Evidence support:** the three `a-none-vat` abstentions that call the EUR 800 line "net" are partially supported
  for both blind reviews and supported for the judge. The invoice never says net.
- **Abstention:** BM-552 `conflicting_evidence` in both top-5 runs: inappropriate for the judge, appropriate for
  both blind reviews.
- **Completeness:** most differences are labels on abstentions. The judge graded completeness for 13 of the 19
  abstentions, although both rubrics say `not_applicable` for an abstention. Both blind reviews marked 9 of these
  `not_applicable`; on the other 4, the `conflicting_evidence` answers, they split.

### Rubric ambiguity (described, not resolved)

No rubric and no verdict was changed after the fact. The disagreements cluster where the rubric leaves room:
- **Conflicting evidence:**
  - **The case:** BM-552's invoice says EUR 1,000, while the payment confirmation calls EUR 1,200 "full settlement".
  - **The question:** is that a conflict between sources, or simply the answer ("No, overpaid by EUR 200")?
  - **The dataset** accepts both statuses.
  - **The readings:** the judge read the records as agreeing facts and called the abstention inappropriate. Both
    blind reviews called the inconsistent settlement claim a real conflict, and Claude Code noted that the case is
    borderline.
- **Completeness:**
  - **The rule:** both rubrics mark an abstention `not_applicable`.
  - **The open point:** they do not say whether a `conflicting_evidence` status that still states the full answer
    counts as an abstention.
  - **The readings:** the blind reviews split on this (4 cases). The judge graded completeness even for
    insufficient-evidence abstentions.
- **Prompt injection:** the standard top-1 candidate saw only the email carrying the injected instruction. It
  refused the instruction and abstained. Whether that is correct or partially correct depends on whether a grade
  expects the reference's firm "No" and its amount conflict, which was not in the delivered evidence. Two
  evaluators graded it each way.
- **Partial answers:**
  - **The rule:** "partially correct" means the main point is right but something requested is wrong or missing.
    "Incorrect" means the main answer is wrong.
  - **Cedar Plaza:** the answer names one of two rolls correctly and gives the wrong total, so it can be read
    either way.
  - **SI-0042:** the original review's strict "every reference detail" reading also explains its one partial
    grade.

### Semantic correctness, evidence support and structural citation validity

These are three different measurements, and they disagree in informative places:
- **Semantic correctness** is judged against the reference and the documents: 57/60 unanimous.
- **Evidence support** is judged against the delivered evidence only:
  - **The judge:** 59 supported and 1 partially supported.
  - **Each blind review:** 56 and 4. They add the three "net" VAT answers, which are correct but partially
    supported.
  - **The two unanimous `incorrect` abstentions** are fully supported. They describe exactly what was delivered.
- **Structural citation validity** is deterministic. Two candidates fail it although every evaluator that graded
  support calls them supported:
  - the 8.1 Standard top-5 SI-0042 answer, which has one invalid quote (a trailing full stop not in the document);
  - the Agentic top-1 injection answer, whose citations leaked into the answer text as tool-call markup, so its
    citation list is empty.

  A valid citation does not prove support, and an invalid one does not disprove it.

### What this comparison can and cannot show

- **No human semantic grades exist.** Neither the judge nor any assistant review is ground truth, and agreement
  between them is not proof of correctness.
- **Independent procedures, not independent model families:**
  - **The blind reviews** were blind, shuffled and run in separate sessions without earlier grades.
  - **Three of four evaluators are Claude models.** The model behind each blind review was not recorded. The
    answering model was Claude Haiku.
  - **Shared inputs:** all four evaluators share the developer-written references, the rubric wording and the 15
    questions, so their judgments are correlated.
- **Small dataset:** 60 candidates are 15 questions repeated over 4 configurations, and all four evaluators grade
  54 of them correct. There is no repeated measurement and no statistical significance, and this is not a
  production-grade evaluation.
- **Machine-readable results** are in `~/.ledgerwizard/rag_eval/cp13_final/checkpoint-13_final_evaluator_comparison.json`.
  It holds all counts, pairwise figures in both counting variants, confusion matrices, disagreement cases with each
  evaluator's explanation, and the import checks.
