# Evaluation, replay and observability

How LedgerWizard records, re-checks and grades its runs, what each verdict means, and what the recorded live
experiments show. This is a reference. The release history is in [CHANGELOG.md](../CHANGELOG.md).

## Evidence base

| Evidence | Size | Kind |
|---|---|---|
| RAG questions (`evaluation/rag_questions.json`) | 15 unique questions | dataset, written by the developer |
| Retrieval relevance judgments (`evaluation/retrieval_queries.json`) | 49 queries | dataset |
| Accounting traces | 7: a six-run baseline plus one rerun | live, recorded |
| Live RAG reports | 7 reports, 79 question-runs | live, recorded |
| Judge run | 60 verdicts over the four 2026-12-01 configurations | live, recorded |
| Annotation sets | Claude Code and ChatGPT reviews, two blind reviews, judge sets | AI-assistant and judge annotations |

The 79 live question-runs are repeated measurements of the same 15 questions:

| Configuration | Runs |
|---|---|
| Standard top-5, top-1 | 15 each |
| Native agentic top-5, top-1 | 15 each |
| LangGraph | 1 |
| LangGraph with MCP retrieval and tracing | 15 |
| Multi-agent | 3 |

These are not 79 independent trials, and no difference between them is claimed to be statistically significant.

**Dataset:**
- **The questions:**
  - 12 are answerable, with expected sources;
  - 3 expect an abstention;
  - categories: natural language 4, identifier/amount 3, multi-document 3, no-answer 3, conflicting evidence 1,
    prompt injection 1.
- **Never used for tuning:** prompts and retrieval were never tuned on the dataset.
- **Never seen by an answering model:** reference fields are loaded only after all answers exist, and only by
  evaluation code.

## Three kinds of evaluation

| | Deterministic metrics | Human grading | LLM judge |
|---|---|---|---|
| Measures | status, sources, citation structure, abstention, trajectory, usage, latency | correctness, completeness, evidence support, abstention | the same rubric as a human |
| Trust | exact, but only for what it checks | the reference | not ground truth; its agreement with others must be measured |
| Here | every report | **none: no person has graded an answer** | one live run (Claude Sonnet 5.5, 60 verdicts) |

**Assistant reviews.** The answer-quality grades that exist are AI assistant reviews, each under its own
evaluator id and never merged:
- Claude Code's development reviews;
- ChatGPT's earlier review, kept only as its stated totals and four named cases;
- blind reviews of the 60 judged answers by Claude Code and by ChatGPT.

A human approval in the review workflow is a `WorkflowDecision`, never a grade.

**Metrics are not answer quality.** Retrieval metrics (recall at K, MRR) ask whether the right documents were found.
Answer quality asks whether the answer is right. One recorded Standard top-1 answer is wrong although its citations
are valid. Status match is called *status match*, never accuracy.

## Deterministic metrics (`rag/evals/metrics.py`)

Every rate is `{n, of, rate}`, so the denominator travels with the number:

| Metric | Denominator |
|---|---|
| Status match | all questions |
| Required sources retrieved, and in the delivered context | the 12 questions with expected sources |
| Correct abstentions | the 3 that expect one |
| Unjustified abstentions | the 11 where abstaining is not acceptable |
| Structurally valid citations | individual citations |
| Answers with all citations verified | model answers (citation-free abstentions count, with nothing to verify) |
| First-retrieval MRR | the 12 questions with expected sources |

**Search metrics** (all over executed searches unless noted):
- **repeated searches:** exact repeats after normalising query and filter, which are not run again; over search
  requests;
- **searches without new evidence:** all their hits were already shown or omitted, or nothing was found;
- **searches whose new evidence was never delivered.**

## Reports and runs (`rag/evaluation.py`)

`ledger-wizard-rag-eval run --pipeline standard|agentic|langgraph|multi_agent` asks each question once, records
every model exchange (request, raw response or error), and grades only after all answers exist.

**Durability:**
- The report is written before the first model call and rewritten atomically after each question.
- An unusable destination costs no call; a failed write stops further calls (`PersistenceError`).
- An interruption keeps the completed questions, the running question's exchanges and the list `not_run`.

**Limits** (live runs):
- **Call and estimated-cost limits** are checked before each question. The cost check assumes a conservative worst
  case.
- **An invocation budget** is enforced at the recording boundary: a call beyond it is refused before it is sent.
- **SDK retries:** live evaluation refuses a client with SDK retries other than 0, so one invocation is one
  request. The configured value and the value observed on the client are recorded separately.

**Failure records:**
- **When:** an exception escaping a pipeline, for example after a successful response.
- **What is kept:** a failed-question record with its exchanges, usage, category and stage. The categories are
  `model_integration`, `api`, `invocation_limit`, `unexpected` and `interrupted`.
- **Effect:** the run stops as fatal, and so does a comparison, on API, model-integration or retrieval-infrastructure
  failures.

**Usage and cost** (`rag/evals/usage.py`):
- **Source:** tokens and cost come only from the recorded exchanges, per question, and run totals are their sum.
  The pipeline's own counters are not used.
- **Unknown usage:**
  - a response LangChain failed to convert still counts;
  - a failed request has unknown usage, never zero;
  - a response without a usage block is counted as unknown.
- **What counts as incurred:** mock usage is zero; replayed usage is recorded usage, never incurred again.
- **Costs** are estimates from configured prices, not billing.

**Comparison.** `compare` runs Standard and native agentic at top-k 5 and top-k 1. It can reuse a recorded Standard
top-5 report as a baseline: it checks the questions, settings and manifest, and grades the baseline with its own
recorded references.

## Replay and parity

Replay feeds recorded model responses back through the current code, with no API call.

**RAG replay** (`ledger-wizard-rag-eval replay REPORT`). Retrieval and context building run again, and the recorded
responses are returned in order.

| Verdict | Meaning |
|---|---|
| **exact** | every rebuilt request (system, messages, tools, as parsed JSON) equals the recorded one; the outcome, answer and every citation verdict (each check, answer-level problems, aggregate state) are unchanged |
| **diagnostic** | a request differs (prompt, tools, question or evidence changed) |
| **not reproduced** | the requests are equal, but the result differs |

- **Trajectory verdict** (separate from the one above): it compares retrieval hits and ranks, delivered context,
  search records, undelivered evidence, termination and counters, with timings excluded. The result is `identical`,
  `different` or `partially_comparable`. The last means equal on every field the recording has, where the recording
  lacks some.
- **Multi-agent:** `exact` also requires the whole workflow record to match: every candidate with its citation
  verdicts, reviews, handoffs, publication decision, termination, parent-graph route, limits and per-role usage.
  Timing is excluded.
- **Not compared:** HTTP bytes and the provider-side model version.
- **A changed prompt is reported, not hidden.** The first 15-question mock multi-agent report replays as
  `diagnostic`, with provenance `incompatible` (prompt fingerprint), because the reviewer prompt was changed
  deliberately afterwards. It is kept that way.

**Accounting trace replay** (`workflow.replay_trace`, `ledger-wizard-replay`) checks two different things:

1. **Execution replay**, available for every trace:
   - *inputs:* system prompt, tool schemas, task message, document hashes, accounting context and configuration (two
     RAG-only settings are exempt);
   - *execution:* termination, tool calls and tool results;
   - *verdicts:* `exact` (inputs compatible, execution identical), `diagnostic` (an input differs) or
     `not_reproduced` (execution differs).
2. **Final-result snapshot verification**, only for traces in format 2:
   - *what is compared:* the stored snapshot of assessments, eligible and posted entries, balances, statements,
     reconciliation and ledger status;
   - *verdict:* any difference makes the replay `not_reproduced`, even with identical tool calls; a format-2 trace
     without its snapshot is `missing`.

All seven recorded traces are **format 1**, so they verify execution only; their final result is reported as
`unavailable` and never manufactured. The final statements are recomputed from the replayed proposal by the current
code, not compared with a recorded result.

**Native-to-LangGraph parity** (`ledger-wizard-rag-eval parity AGENTIC_REPORT`). The recorded native agentic
responses are fed through ChatAnthropic and the LangGraph graph.

- **Behavioural parity:** answers, statuses, citation verdicts, every search (query, filter, status, hits, new,
  already-shown, omitted and undelivered evidence), delivered evidence, termination and call counts.
- **Request comparison**, one of:
  - *structurally identical*;
  - *equal after documented normalization*: only the `caller: {"type": "direct"}` field LangChain echoes on resent
    tool-use blocks, and a single-text assistant turn compared as a text block;
  - *different*.
- **Blind spot:** parity cannot detect a defect in the code both pipelines share (`execute_search`,
  `validate_answer`, `finalize`); that code has its own behaviour tests.

**Current verdicts:**

| Check | Result |
|---|---|
| Live RAG question-runs | 79/79 exact |
| Trajectories | 49 `identical`; the 30 native agentic runs `partially_comparable` (they predate the `undelivered` field) |
| Native-to-LangGraph parity | 30/30 behavioural parity, requests equal after normalization |
| Accounting traces | 7/7 exact on execution, final result unavailable |

## Provenance manifests (`provenance.py`)

Reports and traces carry a versioned manifest. It records:
- the Git commit and dirty state, including untracked source files;
- Python and package versions;
- dataset and scenario fingerprints, and prompt and tool fingerprints;
- pipeline, generation mode, model id and inference settings;
- configured and observed SDK retries;
- embedding and reranker identity, retrieval and chunking settings, agent limits and prices.

What could not be recorded is listed under `unavailable`, with a reason. A model name does not pin the provider-side
version.

**Comparison** classifies each fact as *not applicable*, *known and equal*, *known and different* or *unknown*. The
result is:
- *verified compatible*: every applicable fact is known and equal;
- *incompatible*: a fact differs;
- *partially verifiable*: anything else.

An unknown applicable fact is never treated as verified, and a recorded fact is never filled from current metadata.
Reports older than manifests get a derived manifest marked `legacy`. Environment facts (Git, Python, packages,
prices) are reported as changes, not incompatibilities.

**Model revisions.** A model revision is recorded only when the loader's cache holds exactly one snapshot. A snapshot
name identifies the Hugging Face commit, not a hash of the files.

**In a replay**, several facts come from the recording itself and are therefore equal by construction. Those checked
independently are the scenario, prompt and tool fingerprints, the model id and inference settings, the embedding and
reranker identity, and chunking.

## References and annotations (`rag/evals/dataset.py`, `annotations.py`)

- **Reference integrity.** A saved report is graded only with the references it was graded with. These are confirmed
  by its recorded dataset fingerprint, by Git history, or by a clean recorded commit. Otherwise the report is
  `unverifiable`, or `regraded` with an explicit `--regrade`. A question whose id, scenario or text changed is
  excluded. Duplicate question ids are refused everywhere.
- **Annotation format:**
  - one set per evaluator and report, with correctness, completeness, evidence support, abstention and an
    explanation;
  - `not_recorded` when a source did not grade a field;
  - `stated_totals` for a review that gave only totals, never turned into rows.
- **Identity:**
  - a set may carry the report's SHA-256, and each annotation the fingerprint of the candidate it grades (question
    id, question text and recorded answer);
  - agreement is refused when fingerprints contradict each other;
  - sets transcribed without fingerprints are joined by report and question id and marked *partially verifiable*.
- **Agreement** (`annotations.agreement`) is Cohen's kappa with its pair count. A pair is excluded when either side
  is `not_applicable`, `not_assessable` or `not_recorded`. Kappa is undefined when chance agreement is 1.

## LLM judge (`rag/evals/judge.py`, `judge_runner.py`)

**Inputs.** The judge receives, as untrusted JSON:
- the question;
- the verified reference answer;
- the candidate's status and text;
- every evidence excerpt delivered to the answering model.

It never sees other evaluators' grades, and the answering pipelines never see references or the judge.

**The verdict contract** (rubric `judge-v3`):
- A valid verdict is exactly one complete `submit_verdict` call that is consistent with the candidate. An answered
  candidate needs abstention `not_applicable`; an abstaining one needs its abstention judged.
- Anything else is `invalid_response`, and a raised call is `provider_failure`. Neither is a negative verdict.
- Correctness is judged against the reference; grounding only against the delivered evidence.

**The runner** (`ledger-wizard-rag-eval judge REPORT ...`):
- **Mock by default;** live needs `--live --authorize-live-api-calls`.
- **Before any call** it checks the references, duplicate ids and the destination.
- **Limits:** a global invocation limit and an estimated-cost limit across all reports; SDK retries 0; no retry.
- **Output:** one `llm_judge` annotation set per report, with report and candidate fingerprints.
- **Model settings:** with `--judge-model claude-sonnet-5-5`, set `THINKING=between_tools` (Sonnet 5.5's thinking-off
  setting; it rejects `disabled`). The judge never forces a tool choice.

## Local tracing (`telemetry.py`, `observability.py`)

- **Off by default.** `telemetry.configure` installs a module-local `TracerProvider`, never the global one, with no
  auto-instrumentation.
- **Exporters:** in-memory for tests, or a local JSON-lines file in `~/.ledgerwizard/telemetry`. There is no network
  exporter, and a failing exporter never changes a result.
- **Spans:**
  - one trace per accounting run, question, conversation turn or review decision;
  - `invoke_agent` / `invoke_workflow` at the top; `chat {model}` (CLIENT), `execute_tool`, `retrieval` (local or
    `mcp (stdio)`), `rerank` and `validate` below;
  - multi-agent runs add `invoke_agent researcher`, `invoke_agent reviewer` and `supervisor decide`;
  - a review decision is its own trace, linked to the paused turn.
- **Attributes:** GenAI semantic conventions where they apply (status *Development*), project facts under
  `ledgerwizard.`. Attributes hold identifiers, counts, statuses, durations, usage and cost. They never hold prompts,
  questions, document text, answers, keys or headers; tests check this. Span events are not used.
- **Replays** are marked: `replay chat` spans with provider `ledgerwizard.replay`, and recorded usage under
  `ledgerwizard.recorded_usage.*`. No `gen_ai.usage.*` appears, so replayed usage is never mistaken for new usage.
- **Tools:** `ledger-wizard-observe demo|show`, and the read-only Streamlit tab 📈 Evaluation & observability, which
  shows saved reports, annotations and traces.

## Recorded live experiments

| Run | Model calls | Tokens in / out | Est. cost |
|---|---|---|---|
| Standard top-5 | 15 | 37,122 / 4,902 | $0.006162 |
| Native agentic top-5 | 35 | 80,627 / 7,743 | $0.011934 |
| Standard top-1 | 15 | 20,184 / 4,156 | $0.004096 |
| Native agentic top-1 | 39 | 78,436 / 7,996 | $0.011841 |
| LangGraph, 3 questions (1 recorded via the evaluation path) | 7 | – | $0.002425 |
| LangGraph with MCP retrieval and tracing | 33 | 73,987 / 7,655 | $0.011227 |
| LLM judge (Sonnet 5.5, effort medium) | 60 | 126,657 / 19,241 | $0.445724 |
| Multi-agent, 3 questions | 9 | 21,866 / 2,483 | $0.003428 |

**LangGraph with MCP retrieval and tracing** (15 questions):
- All 15 searches went through the stdio MCP server: 26 tool calls, no local fallback.
- 31/31 citations verified; status match 15/15.
- 145 spans in 15 traces, with no content and no orphans.
- **Latency:** the traced pipeline averaged 4.39 s per question. The whole run took 151 s (about 10 s per
  question): the per-question MCP server start-up and the report write lie outside the traced span. The gap between
  traced questions, about 5.3 s, is inferred from span timestamps, not measured by a span.

**Judge run:** 60 valid verdicts, 0 invalid responses, 0 provider failures.

**Evaluator comparison** (60 answers = 15 questions × 4 configurations; correctness):

| Evaluator | Correct / partial / incorrect |
|---|---|
| Developer-side review by an AI assistant (Claude Code; transcribed, partially verifiable) | 55 / 2 / 3 |
| LLM judge | 55 / 2 / 3 |
| Blind Claude Code review | 56 / 1 / 3 |
| Blind ChatGPT review | 55 / 3 / 2 |

- **Unanimous:** all four agree on 57 of 60, and 54 of those are "correct". So agreement statistics rest on about
  five informative cases.
- **Pairwise correctness kappa:**
  - judge vs the developer-side AI assistant review 0.786 (58/60);
  - judge vs the blind reviews 0.882 and 0.893;
  - blind vs blind 0.765 (58/60).
- **Where they disagree:** all three disagreements are in Standard top-1, in the rubric's grey zones:
  - whether the payment date was required (SI-0042);
  - refusing an injected instruction while abstaining;
  - a total built from one of two rent rolls.

  The judge also disputes the "conflicting evidence" status on BM-552, and the blind reviews mark three VAT
  abstentions "partially supported" for calling an amount *net*.
- **What the agreement means:** all evaluators saw the same developer-written references, three of the four are
  Claude models, and blind review makes the procedures independent, not the model families. Agreement is not proof
  of correctness.

**Three different measurements.** They disagree in informative places:
- *semantic correctness* against the reference;
- *evidence support* against the delivered excerpts;
- *structural citation validity* by code.

For example, two answers that every evaluator grading support called supported fail the citation check (a quote with
an extra full stop, and citations leaked into the answer text). Two abstentions everyone graded `incorrect` are fully
supported by what was delivered: the needed document was never retrieved.

**Multi-agent run:**
- The reviewer accepted all three first candidates, so no live revision exists.
- Two researcher calls and one reviewer call per question; the workflow cost about 1.5 to 1.7 times the
  single-agent LangGraph run on the same questions.
- See [MULTI_AGENT.md](MULTI_AGENT.md).

## Reproducing the results

```
uv run ledger-wizard-replay TRACE.json                   # accounting execution replay, no API call
uv run ledger-wizard-rag-eval replay REPORT.json         # RAG replay (exact / diagnostic / not reproduced)
uv run ledger-wizard-rag-eval parity AGENTIC_REPORT.json # native-to-LangGraph parity
uv run ledger-wizard-rag-eval analyze LABEL=REPORT.json  # metrics and annotations, no retrieval or model call
uv run ledger-wizard-retrieval eval                      # retrieval table, in-memory Qdrant
```

- **Where the artifacts live:** the recorded traces, reports, judge run and annotations are outside the repository
  (`~/.ledgerwizard`), by design: they contain full requests and responses.
- **Public replay:** a curated, checksummed evidence pack with an offline verifier is attached to the
  [v0.13.0 release](https://github.com/dlabutsky/ledger-wizard/releases/tag/v0.13.0) as `ledgerwizard-evidence-v0.13.0.zip`.
- **Requirements:** replays need the cached embedding and reranker models, and never call the API.
- **What a replay shows:** that the current code reproduces the recorded requests and results. It is not new
  evidence about how a model would answer today.

## Limitations of this evaluation

- **Small and single-run:** a small developer-written dataset, one run per configuration, and no run-to-run
  variance.
- **No human grades:** judge quality is measured only as agreement with assistant reviews.
- **Partial provenance:** historical reports and traces lack model revisions and scenario fingerprints, so they are
  *partially verifiable*.
- **Unobservable transport:** retries inside an SDK cannot be seen; derived HTTP attempts are an upper bound.
- **Tracing scope:** MCP spans are host-side only; the judge runner records no per-call latency.

The complete list is in [LIMITATIONS.md](LIMITATIONS.md).
