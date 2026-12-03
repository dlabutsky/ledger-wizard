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
- **Replay usage** is the recorded usage of the earlier run. It is never counted as incurred again.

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
- **Who graded:** annotations record the evaluator type (`human`, `assistant_review`, `unspecified_reviewer`,
  `llm_judge`), and summaries never mix types. The grades of the 61 recorded RAG question-runs are assistant
  reviews. Human annotations exist only for the CP12.2 review decision. The optional LLM judge has been exercised
  with scripted verdicts only.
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
  - Since Checkpoint 13 it also enforces the attempt limit before each model call, at the recording boundary. A
    call beyond it is refused before it is sent, and the run stops as fatal.
  - Inside an agentic question, the token budget is soft (one call can cross it).
- **One authoritative source (since Checkpoint 13):** tokens and cost come from the recorded model exchanges, per
  question and per run.
  - A response that LangChain failed to convert is counted as a conversion failure with its usage.
  - Failed requests are counted with unknown usage; nothing is invented.
  - Run totals are the sum of the questions.
  - Mock usage is zero, and replay usage is never counted as incurred.

  See [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#usage-and-cost-accounting-deferred-finding-resolved).
