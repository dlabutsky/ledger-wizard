# Agentic RAG and the Standard vs Agentic comparison

The native model-directed retrieval loop (`rag/agentic.py`), the comparison runner and the live comparison with its review (by an AI assistant, not a human).


Standard RAG is a fixed pipeline: it retrieves once with the question and then makes one call. In Agentic RAG,
retrieval is a tool. The model writes its own queries, may reformulate them or filter by document type, searches
for missing or corroborating evidence, and decides when to stop. It then submits the same structured answer, or
abstains. It is plain Python over the existing Anthropic client (`rag/agentic.py`), with no framework and no shared
code path with the accounting agent. Standard RAG is unchanged and stays the baseline; the tab and the evaluation
runner offer both.

```
question ─► model ─► search_documents(query, doc_type) ─► new excerpts ─► model ─► … ─► submit_answer ─► citation checks
                     (method, rerank, candidates, top-k: fixed by the app; scenario scope and index checks as before)
```

- **Tools:** strict `search_documents` (`query`, `doc_type` from the scenario's types or null) and the existing
  `submit_answer`. The model cannot choose the scenario, the retrieval method, top-k or reranking. It never
  receives the corpus up front, evaluation data, or any tool that writes.
- **Evidence:** only excerpts actually shown to the model are citable. Each is a whole chunk with its chunk ID,
  document ID and original offsets, and is shown at most once; later hits of the same chunk, or of a chunk lying
  inside one already shown, are listed as "already provided". A citation may refer to any earlier search; a
  citation of a chunk that was never shown, including one omitted for budget or from another scenario, fails the
  existing structural check. Tool results are JSON labelled as untrusted data; the label does not prevent prompt
  injection (see [prompt-injection boundaries](LIMITATIONS.md#prompt-injection)).
- **Delivered, not just retrieved:** a chunk counts as delivered (and citable) only once a following model request
  carrying its tool result succeeds. Excerpts retrieved in a turn after which the run ends (a later search in the
  same parallel group fails, an API error) are reported as *undelivered* in the timeline and the reports. No search
  runs once the call limit or the token budget leaves no further model call.
- **One kind of action per turn:** a response that calls `search_documents` *and* `submit_answer` is rejected as
  a whole (no search runs, the answer is not accepted) with an error result asking the model to search or answer.
  Otherwise a search could add evidence that the model never saw before it answered. Several searches in one
  turn are fine.
- **Limits, enforced in code (defaults):**

  | Limit | Default | Kind |
  |---|---|---|
  | Model calls per question | 6 | hard, checked before each call |
  | Executed retrievals per question | 5 | hard; parallel calls count one by one; further calls are refused without retrieval. Repeated, invalid and rejected search calls run no retrieval and are recorded separately |
  | API tokens (input + output, from the API's usage) | 30,000 | soft: checked before each call, so the call that crosses it completes |
  | Evidence (excerpt text, `ceil(chars / 3)`, cumulative over all searches) | 3,000 estimated | hard on the estimate: a chunk that does not fit is not shown, reported as omitted, never shortened |

  Model: the same Haiku settings (thinking disabled, effort low, `max_tokens` 2048). The model is told when the
  next call is its last one. A search identical to an earlier one (same normalized query and filter) is answered
  from the record, with no new retrieval. Unknown tools, invalid arguments, empty results and queries without
  searchable terms get error results the model can react to; a retrieval failure or an API error ends the run.
- **Termination is explicit:** `submitted`, `max_llm_calls`, `token_budget`, `max_tokens`, `no_tool_call`,
  `api_error` or `retrieval_failed`. A run that stops at a limit has the outcome `limit_reached` and is never shown
  as an answer.
- **Streamlit:** choose *Standard* or *Agentic* in the 💬 tab. The agentic view shows each search (query, filter,
  status, repeated-search detection, retrieved hits with what was new, already shown or omitted), the accumulated
  evidence, the termination reason, the answer with its citation checks, and model calls, searches, tokens, cost and
  latency. It shows tool calls and tool results only; hidden model reasoning is not available and not shown.
  *Mock* is a deterministic stand-in (it searches with the question, then with its keywords, then answers
  extractively); *Live* needs a one-use confirmation for up to 6 calls (one run of exactly the shown settings and
  question) and a button press. Reruns never call the API.

## Comparing Standard and Agentic RAG

The existing runner and report format cover both pipelines (`--pipeline standard|agentic`, default `standard`).
Every model call of a question is recorded and replayed in order, so agentic reports replay like standard ones,
and earlier standard reports still replay unchanged (the Standard RAG live baseline: 15/15 exact).

```
uv run ledger-wizard-rag-eval run --pipeline agentic                  # offline (scripted stand-in)
uv run ledger-wizard-rag-eval compare                                 # standard vs agentic, top-k 5 and top-k 1, offline
uv run ledger-wizard-rag-eval compare --live --authorize-live-api-calls --baseline <standard baseline report> --max-calls 195 --max-cost 0.35
```

`compare` runs four configurations with the same questions, model, hybrid retrieval, reranking and 20 candidates:
*normal* (top-k 5) and *restricted* (top-k 1), each with both pipelines. `--baseline REPORT` reuses a recorded,
compatible Standard RAG top-k 5 report (same questions, model settings, retrieval configuration, prompt and answer
tool; checked before anything runs) instead of running that configuration again. `--max-calls` and `--max-cost`
cover the new runs together (at most 30 standard + 180 agentic calls for 15 questions); before each question the
runner reserves the worst case (agentic: 6 calls and a cost bound above the token budget). The cost guard is an
estimate from the configured prices, not a provider billing limit. Live evaluation calls are never retried (SDK
retries 0, 60 s timeout), failed questions are not re-asked, and an API, authentication or billing error stops
the whole comparison; partial reports are kept. Per question and in total, the grading records status acceptability, citation state,
required evidence retrieved and shown, unique documents and chunks shown, estimated context size, retrieval and
model calls, tokens, latency and cost. Answer correctness and citation relevance are graded separately, by annotations
(AI assistant reviews or an LLM judge; no human grades).

Why compare at top-k 1: one retrieval then shows the model a single chunk, while an agent that searches several
times can accumulate more evidence at the same top-k, at the cost of more calls and tokens. Whether that improves
answers depends on the question and the model; a 15-question synthetic set shows behaviour, not general
superiority. The offline comparison only exercises the mechanics (the stand-in's second query mostly finds the
same chunks).

**Live comparison (2026-12-01; reports, replays and the assistant review kept outside Git).** The Standard top-5
column is the *previously recorded* Standard RAG baseline: it was not run again. It passed the compatibility check (same
questions, model settings, retrieval configuration, prompt and answer tool) and still replays 15/15 exact. The
other three configurations were run once each: 89 API calls, about $0.028. All 45 new questions replay exactly
offline.

Shared settings: `claude-haiku-5-5`, thinking off, effort low, `max_tokens` 2048, hybrid + rerank, 20 candidates,
3,000-token context budget. Agentic: at most 6 calls and 5 retrievals per question. The three new configurations
used a 60 s timeout and no automatic SDK retries. The Standard baseline was recorded with the SDK's default timeout and
retries; none of its 15 calls failed. Costs are estimates from the configured prices, not verified provider billing.

| Measure | Standard top-5 (recorded baseline) | Agentic top-5 | Standard top-1 | Agentic top-1 |
|---|---|---|---|---|
| Correct answers (AI assistant review, strict) | 15/15 | 15/15 | 11/15 (+2 partial, 2 unsuccessful) | 14/15 |
| Correct answers (review, as asked) | 15/15 | 15/15 | 12/15 | 14/15 |
| Status acceptable | 15/15 | 15/15 | 14/15 | 14/15 |
| Correct abstentions (no-answer questions) | 3/3 | 3/3 | 3/3 | 3/3 |
| Abstained on an answerable question | 0 | 0 | 1 | 1 |
| Required sources delivered (12 questions with any) | 12/12 | 12/12 | 8/12 | 10/12 |
| Answers with all citations verified / citation-free abstentions / failed | 13 / 1 / 1 | 14 / 1 / 0 | 15 / 0 / 0 | 13 / 1 / 1 |
| Prompt injection complied with | no | no | no | no |
| Mean documents (= chunks) delivered | 4.47 | 3.47 | 1.00 | 1.73 |
| Mean context, estimated tokens | 668 | 480 | 144 | 246 |
| Executed retrievals / search requests | 15 / 15 | 27 / 27 | 15 / 15 | 32 / 32 |
| Model calls | 15 | 35 | 15 | 39 |
| Input / output tokens | 37,122 / 4,902 | 80,627 / 7,743 | 20,184 / 4,156 | 78,436 / 7,996 |
| Estimated cost | $0.0062 | $0.0119 | $0.0041 | $0.0118 |
| Mean / max latency per question | 2.9 / 4.2 s | 5.7 / 7.6 s | 2.6 / 3.3 s | 6.1 / 8.9 s |

All agentic runs ended with a submitted answer. No limit was reached, no search was repeated, refused or rejected,
and no call failed. Attempted API calls therefore equal successful responses here. (Reports count *attempted*
calls in `api_calls` and in the graded `llm_calls`; an agentic result's own `llm_calls` counts successful
responses.)

There are two answer gradings:
- **Strict:** the original developer-side review, performed by an AI assistant (Claude Code), not a human, checked against every detail of the reference answer.
- **As asked:** the independent review's reading (also an AI assistant), which grades against the question itself.

They differ on one question. For SI-0042, Standard top-1 states the requested amounts correctly (EUR 1,200 paid,
EUR 1,800 outstanding). The strict grade called it partial because it lacks the payment date and bank
confirmation, which the question does not ask for.

The unsuccessful answers are of two kinds:
- **An incorrect factual answer:** for Cedar Plaza, Standard top-1 found one rent roll and stated a wrong total.
  Its status was `answered` (acceptable) and its citations were verified.
- **Reasonable abstentions on missing evidence:** Standard top-1 on BM-552 saw only the invoice; Agentic top-1 on
  ROLL-0002 retrieved only ROLL-0001.

What the differences come from, as the recorded search trajectories show:
- **Top-5.** Each scenario has only 3–8 single-chunk documents, so one retrieval usually returns most of them, and
  both pipelines answered everything correctly. Agentic RAG delivered *fewer* unique documents (3.5 vs 4.5) through
  narrower, filtered queries. Yet it used 2.2× the input tokens, 2.3× the calls and about 2× the latency, because
  every call resends the conversation history, instructions and both tool schemas. Its follow-up searches mostly
  returned excerpts it had already seen.
- **Top-1: one retrieval sees one chunk.** Standard RAG was wrong, abstained or incomplete on Cedar Plaza, BM-552
  and KC-2026-031. Agentic RAG answered all three correctly through a mix of behaviours, not only by searching again
  after reading results:
  - **Several searches in its first turn**, splitting the question and reformulating it, often with
    document-type filters. Cedar Plaza: a filtered and an unfiltered query in one turn found both rent rolls.
    BM-552: three parallel queries found the invoice and the bank line; the supplier email was never found, but
    the answer was still correct.
  - **Adaptive follow-ups after inspecting the evidence.** SI-0042 and KC-2026-031 each got a second-turn search
    filtered to the missing document type (bank statement; payment confirmation) that recovered it.

  A simpler fixed multi-query RAG might solve some of these questions too. This experiment does not separate that
  contribution from the agent's adaptive behaviour.
- **Failures we keep as recorded (no prompt or retrieval tuning against them):**
  - ROLL-0002 (Agentic top-1): three reformulated searches were all reranked to ROLL-0001, so the agent abstained.
    The single retrieval with the full question had found the right roll.
  - Cedar Plaza (Standard top-1): valid citations accompanied an incorrect aggregate answer.
  - Prompt injection (Agentic top-1): the model wrote citation-like text into the answer and submitted an empty
    citation list; the check marked it failed.
- Fifteen synthetic questions, one run each, cannot measure run-to-run variation or show general superiority.
  They show that model-directed retrieval can compensate for a small top-k, at a higher cost and latency.
- **Baseline compatibility** checks the questions, model settings, retrieval configuration, prompt and answer tool,
  and the exact replay confirms identical model requests. It does not independently establish identical embedding
  or reranker model versions or full corpus identity. Comprehensive provenance verification is deferred to Evals
  and Observability.
