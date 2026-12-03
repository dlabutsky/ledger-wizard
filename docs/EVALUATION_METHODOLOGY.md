# Evaluation methodology: replay, parity, evidence and their limits

How results in this repository are verified, what each verdict means, and what it does not establish.

## Accounting trace replay

A live accounting run is recorded as a trace in `~/.ledgerwizard/traces`, outside Git. Replay feeds the
recorded model responses back through the current tools, validation and accounting code, with no API call.

- **Input compatibility:** the system prompt, tool schemas, task message, document hashes, accounting context and
  configuration fields.
  - The two RAG-only settings (`rag_timeout_s`, `rag_max_retries`) are exempt; the accounting agent never reads
    them.
  - Any other missing or unknown field counts as an incompatibility.
- **Execution results:** termination, the tool calls and their results.
- **Verdicts:**
  - **exact:** inputs compatible and results identical;
  - **diagnostic:** an input differs;
  - **not reproduced:** inputs compatible but results differ.
- **Final result (since Checkpoint 13, trace format 2):** a snapshot of assessments, eligible and posted entries,
  balances, statements, reconciliation and ledger status (no timings or ids). Any difference makes the replay
  **not reproduced**, even when every tool call is identical. Format-1 traces report the comparison as
  *unavailable*; no snapshot is manufactured for them.
- **Provenance:** reported next to the verdict (see [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#provenance-manifests)).
- **Current verdicts:** all seven recorded traces replay as exact reproductions of their execution. Their final
  result is unavailable, and their provenance is partially verifiable. That is the six-run baseline plus one
  separate rerun, see [ACCOUNTING_AGENT.md](ACCOUNTING_AGENT.md).

## RAG report replay

`ledger-wizard-rag-eval replay` re-runs retrieval and context construction and feeds the recorded responses back
in order.

- **exact:** the rebuilt request payloads (system, messages, tools, compared as parsed JSON) equal the recorded
  ones. The outcome and answer must also be unchanged, and so must the citation verdicts: every individual check,
  the answer-level `citation_problems` and the aggregate `citation_state`. For reports from before 8.2, the
  aggregate is derived from their own saved checks.
- A differing request makes the replay **diagnostic**.
- **Provenance** is reported separately: *verified compatible*, *incompatible* or *partially verifiable*. Reports
  without a manifest get a derived legacy manifest from their own fields only. See
  [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#provenance-manifests).
- **Not compared:** HTTP bytes and the provider-side model version. Historical reports also lack embedding and
  reranker revisions and scenario fingerprints, so they are partially verifiable at best.
- **Baseline reuse:** `compare --baseline` checks the questions, model settings, retrieval configuration, prompt
  and answer tool, and refuses a baseline whose manifest is incompatible.
- **Replay usage** is the recorded usage of the earlier run. It is never counted as incurred again. Replay spans
  are labelled as replays and carry recorded usage only (`ledgerwizard.recorded_usage.*`).
- **Failure records** (13.1): a question whose pipeline raised is kept with its exchanges and failure category. Its
  replay must reproduce the same category to be exact.
- **Trajectory** (13.2): a second, separate verdict compares retrieval hits and ranks, delivered context, search
  records, undelivered evidence, termination and counters (timings excluded) on the fields the recording has:
  `identical`, `different` or `partially_comparable`. "Exact" keeps its earlier meaning (request and result).

## Native vs LangGraph parity

`ledger-wizard-rag-eval parity <native agentic report>` feeds recorded native responses through ChatAnthropic
and the LangGraph graph. It reports two things separately.

- **Behavioural parity:** answers, statuses, citation verdicts, every search (query, filter, status, hits, new,
  already-shown, omitted and undelivered evidence), delivered evidence, termination and call counts.
- **Request comparison**, on the request payloads as parsed JSON (key order and HTTP bytes are not compared):
  - *structurally identical*;
  - *equal after documented normalization*: only `caller: {"type": "direct"}` removed from resent `tool_use`
    blocks, and a single-text assistant turn compared as a text block;
  - *different*.
- **What parity cannot detect:** a defect in the code both pipelines share (`execute_search`, `validate_answer`,
  `finalize`). That code has its own deterministic behaviour tests.

## Scripted models versus real models

- **What offline tests use:** the extractive mock, the agentic stand-in, scripted responses and replays. They
  verify the pipelines' plumbing, limits and checks.
- **What they cannot show:** answer quality or a real model's behaviour, including its response to injected
  instructions. Only the live runs, which are small, show that: see [RAG.md](RAG.md),
  [AGENTIC_RAG.md](AGENTIC_RAG.md) and [LANGCHAIN_LANGGRAPH.md](LANGCHAIN_LANGGRAPH.md).
- **Answer correctness and citation relevance:** graded against the source documents. A verified citation is a
  structural check, not proof that the answer is correct.
- **Who graded:** annotations record the evaluator type (`human`, `assistant_review`, `llm_judge`) and id, and
  summaries never mix them.
  - The grades of the recorded RAG question-runs are AI assistant reviews: Claude Code, and ChatGPT's independent
    9.2 review under a different rubric. They are kept apart.
  - Since Checkpoint 13.4 there is also one live LLM judge run (Claude Sonnet 5.5), and the final analysis added two
    blind assistant reviews (Claude Code, ChatGPT) of the same 60 candidates. All four evaluators are kept apart.
  - **No human answer-quality grades exist.** The CP12.2 approval is a workflow decision based on ChatGPT's review,
    not a grade.
  - **Agreement between evaluators is not correctness.** Blind review separates the procedures, but the evaluators
    share the references, the rubric and the questions, and most are Claude models. See
    [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#final-evaluator-comparison).
- **Which references:** a saved report is re-graded only with the references it was graded with. These are
  confirmed by its recorded dataset fingerprint, Git history or a clean recorded commit. Otherwise the run is
  labelled *unverifiable*, or *regraded* on explicit request. Questions whose id, scenario or text changed are
  excluded.
- **Which candidate:** annotations and judge verdicts can carry report and candidate fingerprints. Agreement is
  refused when they contradict each other.
- **Only supported grades** (13.2): an annotation exists only for a case its source graded. Aggregate totals a
  review stated are kept as stated totals and never turned into per-question rows. That is why no per-question
  agreement with ChatGPT's 9.2 review is reported. Per-question agreement exists only for the later blind reviews,
  whose every row was graded and is tied to its candidate by fingerprint.
- **Durability** (13.2): reports are written before the first model call and after every question or verdict; a
  failed write stops further calls.
- **Counting:** the 61 question-runs repeat 15 unique questions. Rates always carry their denominator, and no
  difference is claimed to be statistically significant.

## Prompt injection: what the controls do and do not do

Document text reaches the model only inside tool results or a sources block, as JSON labelled as untrusted data.
The delimiting keeps it structurally apart from the instructions, but it does **not** prevent prompt injection: a
model can still act on text it reads.

What limits the effect of injected text:
- **Restricted, read-only tools.** The RAG agents can only search and submit an answer. The accounting agent can
  read documents and context and submit a proposal; it has no tool that approves or posts.
- **Scenario isolation.** Every search is scoped to one scenario, and results are re-checked.
- **Deterministic validation.** Statuses, posting, balances and reconciliation come from code, never from model
  text; agent flags can only downgrade a status.
- **Evidence-delivery and citation checks.** A citation must point to delivered evidence and quote it verbatim.
- **Bounded execution.** Call, retrieval and token limits.

These controls reduce what injected text can achieve. They do not make the system immune.

Recorded live behaviour so far: the scenario C injection and the dataset's injection question were not acted on
in the runs listed in the linked documents. That covers one example in a few runs, not general resistance.

## Usage, cost and limits

- **Costs are estimates** from the configured prices, not provider billing.
- **When limits are checked:**
  - The evaluation runner checks the call and cost limits before each question.
  - Since Checkpoint 13 it also enforces a limit on logical invocations before each model call, at the recording
    boundary. An invocation beyond it is refused before it reaches the client, and the run stops as fatal.
  - A logical invocation is not an observed HTTP attempt. Live evaluation therefore refuses clients with SDK
    retries other than 0, and derives attempts only when zero retries are known.
  - Inside an agentic question, the token budget is soft (one call can cross it).
- **One authoritative source (since Checkpoint 13):** tokens and cost come from the recorded model exchanges, per
  question and per run.
  - A response that LangChain failed to convert is counted as a conversion failure with its usage.
  - Failed requests are counted with unknown usage; nothing is invented.
  - Run totals are the sum of the questions.
  - Mock usage is zero, and replay usage is never counted as incurred.

  See [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#usage-and-cost-accounting-deferred-finding-resolved).
