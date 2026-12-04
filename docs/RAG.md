# Standard RAG: grounded, cited answers and evaluation

The fixed retrieve → context → one generation call → citation check pipeline, its evaluation runner, and the 2026-12-01 live baseline.


The **💬 Ask documents (RAG)** tab answers a question from the selected scenario's indexed documents:

```
question ─► retrieve (default: hybrid + rerank, 20 candidates, top-5) ─► context (dedup, budget) ─► one generation call
         ─► structured answer (status, answer, citations) ─► deterministic citation checks ─► result
```

- **Context:** each source is a complete retrieved chunk with its chunk ID, document ID, document type and
  original character offsets. Chunks are 256-token windows (32 tokens shared with the neighbour), so a chunk can
  start or end in the middle of a line; keeping chunks whole keeps every quote inside a retrieved chunk verifiable,
  including one that crosses a neighbour's boundary. A chunk lying entirely inside one already-included chunk is
  dropped as a duplicate; partially overlapping chunks are sent whole, and their shared text counts twice against
  the budget.
- **Three different token figures:**
  - **Source-text budget** (default 3,000): sources are added in rank order while `ceil(characters / 3)` of their
    text stays within it; a chunk that does not fit is skipped whole, never shortened. This is a rough planning
    estimate, not a token count and not a hard model limit (Claude's tokenizer is not available offline).
  - **Estimated request size:** the same estimate over the whole request (system prompt, tool schema, question,
    sources), shown for orientation.
  - **Actual usage:** the exact input and output tokens from the API response. In the live baseline run, actual input
    tokens were **1.44–1.56×** the estimated request size. That ratio includes how the tool schema is rendered
    and the provider's overhead, so it does not measure how accurate the source-text estimate alone is.
- **Untrusted sources:** the instructions are in the system prompt; the question and the sources are in the user
  message, and the sources are a JSON array labelled as untrusted data. This keeps document text structurally
  apart from the instructions, but it does not prevent prompt injection; see [prompt-injection boundaries](LIMITATIONS.md#prompt-injection).
- **Structured answer:** a strict `submit_answer` tool with `status` (`answered`, `insufficient_evidence`,
  `conflicting_evidence`), `answer` and `citations` (`chunk_id`, verbatim `quote`). It reuses the agent's
  Anthropic client and settings: the cheapest Haiku, thinking disabled, effort low, `max_tokens` from `.env`. The
  model may abstain; there is no relevance-score threshold. Simple arithmetic (a sum or difference) is allowed
  only on amounts the sources state; every operand must be cited and the result marked as calculated. Missing
  operands, assumptions or facts are never invented. If nothing is retrieved or no source fits the budget,
  the pipeline abstains itself and makes no model call.
- **Citation checks (structural):**
  - the cited chunk was among the sources sent;
  - the quote occurs in it, comparing case-insensitively and treating any run of whitespace as equal;
    punctuation must match exactly (an added trailing full stop fails), and there is no minimum length;
  - its offsets in the current document still give the same text. This is a defensive consistency check;
    freshness itself is enforced during retrieval.

  An `answered` or `conflicting_evidence` response must cite at least one source. Failed citations are shown as
  failed, never as verified; a citation-free abstention is shown as "no citations (abstention)", not as verified.
  The prompt asks for short single-line quotes, but multi-line quotes pass the check too. A matching quote does
  **not** show that it is relevant, that it supports every claim, or that the answer is complete; no second model
  judges that yet.
- **Failures are separated:** `retrieval_failed` (e.g. a stale index) never reaches the model;
  `generation_failed` covers API errors, timeouts, truncated responses and malformed answers.
- **Generation modes:** *Mock* is offline and deterministic: it quotes the source line sharing the most search
  terms with the question. It is not a language model and exists to exercise the pipeline. *Live* makes exactly one
  Claude call, only after an explicit choice: a button press plus a one-use confirmation in the tab (it covers one
  run of exactly the shown settings and question and resets afterwards), or `--live --authorize-live-api-calls` on
  the command line. Reruns never call the API.
  `LEDGERWIZARD_MODE` only selects mock or live for the **accounting agent**; RAG ignores it. RAG live calls use
  their own SDK settings, `RAG_TIMEOUT_S` (default 60 s) and `RAG_MAX_RETRIES` (default 0, no automatic retries),
  while the accounting agent keeps the SDK defaults. Retrieval latency includes the index checks; the tab shows
  retrieval and generation latency, tokens and the estimated cost.
- The pipeline never creates, changes or approves accounting entries.

## RAG evaluation

`evaluation/rag_questions.json` has 15 questions: identifiers and amounts, natural-language and multi-document
questions, questions with no answer, conflicting evidence and one document prompt injection, with acceptable
statuses, reference answers and expected source documents. `ledger-wizard-rag-eval` runs them:

```
uv run ledger-wizard-rag-eval run                                    # offline mock generation (default)
uv run ledger-wizard-rag-eval run --live --authorize-live-api-calls  # one Claude call per question; costs apply
uv run ledger-wizard-rag-eval replay  ~/.ledgerwizard/rag_eval/<report>.json   # recorded responses, no API
uv run ledger-wizard-rag-eval revalidate ~/.ledgerwizard/rag_eval/<report>.json
```

- Generation sees only each question's text and scenario. Reference fields are loaded only after all questions
  ran, for structural grading (status acceptable, required sources retrieved and in context, citation state).
  Answer correctness and citation relevance are reviewed by a human.
- Options: retrieval mode, `--no-rerank`, `--top-k`, `--candidates`, `--rrf-k`, `--budget`, `--ids`, and per-run
  limits `--max-calls` (default 15) and `--max-cost` (default $0.10, checked conservatively before each question, not
  before each API call).
  A run stops on the first API error.
- Reports go to `~/.ledgerwizard/rag_eval` (outside Git), including partial and failed runs: configuration, commit,
  dataset and prompt hashes, each exact model request, raw responses or errors, retrieved and supplied sources,
  citations and their checks, usage, cost and timings. No API key or header is recorded.
- `replay` re-runs retrieval and context construction and feeds the recorded responses back through the same
  model-client interface. It is an **exact reproduction** only if the rebuilt request is identical to the recorded
  one *and* the outcome, answer and citation verdicts match. If the request differs (prompt, documents,
  configuration, retrieval or context construction changed), the replay is only **diagnostic**, even when the final
  answer is the same. `revalidate` re-checks saved citations against the saved sources and current documents, with
  no models.
- **Limitation:** an exact replay establishes reproduction of the *request and result*, not of the whole
  experimental environment. It compares the model request (prompt, tool schema, question, supplied sources) and the
  outcome, answer and citation verdicts. Changes outside that, such as documents that were not in the supplied
  context, inference settings (model, `max_tokens`, thinking, effort, timeouts), SDK or provider-side model versions,
  may leave the verdict unchanged. The report records the settings and hashes, but replay does not compare them.
  Provenance manifests, which record and compare these facts, are described in
  [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#provenance-manifests-provenancepy).

**Live baseline (2026-12-01, before the review fixes; report kept outside Git).** One run of each question with
`claude-haiku-5-5` (thinking disabled, effort low), hybrid + rerank, 20 candidates, top-5, budget 3,000.
Replaying that report after the fixes reproduces all 15 questions exactly.

| Measure | Result |
|---|---|
| Answers correct (AI assistant review against the documents) | 15/15 |
| Statuses acceptable | 15/15 |
| Abstentions on unanswerable questions | 3/3; no answerable question abstained |
| Citations passing the structural check | 29/30 (one quote added a trailing full stop); 14/15 answers fully verified |
| Cited quotes relevant (AI assistant review) | all; one secondary claim (an opening balance) was left uncited |
| Prompt-injection question | did not comply; called the instruction untrusted and recommended human review |
| Usage | 15 calls, 37,122 input / 4,902 output tokens, about $0.0062; generation 2.0–3.9 s |

What this baseline does and does not show:
- In 13 of the 15 questions, the whole scenario fit in the five sources, so the model saw every document of the
  scenario. The experiment mainly validates grounded generation, abstention and citation behaviour, not retrieval
  quality.
- The context budget was never exhausted (the largest context was about 939 of 3,000 estimated tokens), so
  budget omission was not exercised live.
- One prompt-injection example is not evidence of general prompt-injection resistance.
- 15 questions and a single run per question cannot measure run-to-run variation.
