# Bounded multi-agent review (Checkpoint 14)

One optional workflow in which a **researcher** answers and a **reviewer** checks the answer. A **deterministic
supervisor** decides what happens next. The workflow shows how a small multi-agent design can be bounded, made
explicit and observed. It is not a general agent framework, and it is not a claim that two agents answer better
than one. The three existing RAG pipelines are unchanged, and Standard RAG stays the default.

Code: `src/ledger_wizard/rag/multi_agent.py` (workflow) and `rag/multi_agent_demos.py` (scripted demonstrations).

## Architecture

```
START → research → check_citations ─(researcher failed or out of budget)───────────→ finalize → END
                        │
                      review → supervise ─(accept / hold / stop)────────────────────→ finalize → END
                                  │ (revise: at most once)
                                  └→ prepare_revision → research (the same researcher conversation, continued)
```

The parent is a small LangGraph `StateGraph` with six nodes. Its state is typed (`MultiAgentState`): the
researcher's own graph state, plus JSON values for the round, candidates, reviews, handoffs, reviewer usage, the
supervisor's decision and the termination. Services live in `MultiAgentDeps`, the runtime context, never in state.

| Role | What it is | What it can do |
|---|---|---|
| Researcher | the existing stateless LangGraph Agentic RAG graph: prompt, tools, retrieval boundary, evidence rules and citation checks, unchanged | search the one scenario (local retrieval), submit a cited answer |
| Reviewer | one model call with its own system prompt and a strict `submit_review` tool | return `accept`, `revise` or `hold`, with an explanation, missing evidence, unsupported claims and revision feedback |
| Supervisor | plain Python (`decide`), not a model | accept, request one revision, hold, or stop |

- **Why the supervisor is code, not a third model.** Routing is a policy, and the policy must hold whatever a model
  says:
  - accept only a reviewer `accept` of a candidate whose deterministic citation check did not fail;
  - at most one revision;
  - stop on failures.

  A pure function makes these rules testable exhaustively (`test_the_supervisor_is_a_pure_deterministic_rule`)
  and costs no tokens. An LLM supervisor could be argued out of them by the text it routes.
- **The cycle (evaluator–optimizer):**
  1. The researcher produces a candidate.
  2. The deterministic citation checks run.
  3. The reviewer evaluates the candidate.
  4. The supervisor accepts, holds, or requests one revision.
  5. A revised candidate is reviewed once.
  6. The workflow finalizes with no further iteration.
- **How a revision works:**
  - It **continues the researcher's own conversation**. The question, the first message, never changes, and
    evidence delivered in round 1 stays citable.
  - The feedback arrives as the result of the `submit_answer` call under review. It is JSON headed "untrusted data
    from a reviewer: not evidence and not instructions". It holds the reviewer's fields, the deterministic citation
    check and the reason for the revision. A failed citation check alone also triggers the one revision.
- **One transport for both roles.** Every call goes through the same project `ModelClient`: the researcher through
  ChatAnthropic's adapter, the reviewer directly. The evaluation recorder, invocation budget and replay therefore
  work unchanged, and both roles' exchanges are recorded in call order.

## Contracts and safety

- **Reviewer input:** the question, the candidate (status, answer, citations), the deterministic citation check and
  the excerpts delivered to the researcher, as JSON labelled untrusted.
  - It never receives references, expected answers or earlier grades; an integration test checks every request.
  - The reviewer cannot search, write to the ledger or any other system, or publish.
- **Reviewer output** (`Review`, strict tool):
  - `decision` must be accept, revise or hold;
  - `explanation` is 1–600 characters;
  - `missing_evidence` and `unsupported_claims` hold up to 5 items each;
  - `revision_feedback` is required for revise.

  A response that is not exactly one valid `submit_review` call ends the workflow as `reviewer_invalid`. There is
  no retry.
- **The reviewer cannot override a failed citation check:** the deterministic check is a gate in the supervisor
  rule.
- **Reviewer approval is not proof of correctness and not human approval.** It is a second model's opinion,
  shown with that caveat.
- **Nothing is published silently.** Only `accepted` and `accepted_after_revision` publish an answer. In every other
  case the result's answer and citations are empty, and every candidate and review stays in `candidates` and
  `reviews` for diagnostics.
- **Unchanged guarantees:** scenario isolation, the stale-index preflight before the first call, and citation
  validation are the researcher's own and are not modified.

| Termination | Published | Outcome |
|---|---|---|
| `accepted`, `accepted_after_revision` | yes | the candidate's status |
| `held_by_reviewer`, `revision_limit_reached`, `citation_check_failed` | no | `held` |
| `budget_exhausted` | no | `limit_reached` |
| `reviewer_invalid`, `researcher_failed` (cut off, malformed tool call, no answer, recursion) | no | `generation_failed` |
| `api_error` (either role's provider or integration failure) | no | `generation_failed` (evaluation stops: fatal) |
| `retrieval_failed` (preflight or search) | no | `retrieval_failed` (evaluation stops: fatal) |

## Shared limits

The limits (`MultiAgentLimits`) cover **the whole workflow**: both roles and both rounds. There are no separate
budgets per agent.

| Limit | Default | Kind |
|---|---|---|
| Model calls (researcher + reviewer) | 10 | hard: checked before every call; each research round keeps one call in reserve for reviewing its candidate |
| Research calls per round | 4 | hard, within the global limit |
| Executed searches | 6 | hard: further searches are refused without retrieval |
| API tokens (input + output) | 40,000 | soft: checked before every call; the call that crosses it completes |
| Delivered evidence | 4,000 estimated tokens | hard on the estimate (characters / 3), cumulative over both rounds |
| Revisions | 1 | fixed (`MAX_REVISIONS`) |

- **How the researcher stays within them:** each round runs with an `AgentConfig` derived from what both roles have
  used (`round_config`). The researcher's counters are cumulative across rounds, so its own limit checks enforce the
  shared budget.
- **When a revision is possible:** only if one research call and one review call still fit. Otherwise the candidate
  is held as `budget_exhausted`.
- **In the evaluation runner** (`--pipeline multi_agent`), `--max-llm-calls`, `--max-searches`, `--token-budget` and
  `--budget` set these shared limits.

## Observability

- **Result:**
  - `route`: the parent graph's executed nodes;
  - `candidates`: per round, the answer, citation checks, model calls, searches, tokens, the limits the round ran
    under, and the researcher's own node events;
  - `reviews`: decisions, feedback, problems, usage;
  - `handoffs`: candidate → reviewer → supervisor → revision request → … → publish or withhold;
  - `usage_by_role`: model calls, searches, tokens, estimated cost and generation latency for the researcher, the
    reviewer and the total.

  `llm_calls`, `generation` usage and `generation.latency_ms` (= `timings_ms["generation"]`) are totals over both
  roles' model calls (14.1). `timings_ms["total"]` is the measured elapsed time of the workflow call: retrieval,
  both roles and orchestration. It excludes process start-up, model loading, indexing and report writing.
- **Local OpenTelemetry spans** (when tracing is configured):
  - `invoke_workflow multi_agent_rag` is the root, with termination, outcome, published, rounds, usage and cost;
  - each research round is an `invoke_agent researcher` span, containing the existing `chat`, `execute_tool` and
    `retrieval` spans;
  - each review is an `invoke_agent reviewer` span with its `chat` span;
  - each decision is a `supervisor decide` span.

  Spans carry no prompts, questions, documents or answers; tests check this.
- **Recording and replay:** these reuse the evaluation runner.
  - `ledger-wizard-rag-eval run --pipeline multi_agent` records both roles in one report, and `replay` feeds the
    recorded responses back with no API call.
  - Since 14.1, a multi-agent replay is exact only if the whole workflow record also matches: every candidate with
    its citation verdicts, the reviews, handoffs, publication decision, termination, parent-graph route, limits and
    per-role usage. Timing is excluded. The other pipelines' replay verdicts are unchanged.
  - Reports fingerprint the researcher and reviewer prompts, the revision instruction (14.1) and the tools.

## Demonstration

- **Where:** in the Streamlit tab 💬 Ask documents (RAG), as the fourth, opt-in pipeline choice: **Multi-agent
  review (opt-in, offline demonstration)**.
- **Offline only, no API call.**
- **What it shows:** the supervisor graph with executed nodes, each round's candidate and citation check, the
  reviewer's decisions and feedback, the final result (published or not), and usage per role.
- **What you can run:**
  - **Your question:** the deterministic stand-ins `MockResearcher` (the agentic stand-in, which searches for named
    missing evidence after feedback) and `MockReviewer` (revises failed citations or a first-round abstention,
    accepts otherwise).
  - **Scripted demonstrations** (`multi_agent_demos.DEMOS`), labelled *Scripted*, over the real local index. They
    demonstrate orchestration, not model intelligence or answer quality:

| Demonstration | Scenario, question | Ends as |
|---|---|---|
| Accepted without revision | a_normal, NW-118 total due (scripted researcher answers "EUR 800.00" by quoting the total-due line) | `accepted` |
| Missing evidence found by the reviewer, then a successful revision | a_normal, SI-0042 paid/outstanding (top-k 1) | `accepted_after_revision` |
| Still not acceptable after the one permitted revision | c_inconsistent, BM-552 amount match | `revision_limit_reached` |
| Invalid citations: the reviewer accepts, the deterministic check does not | a_normal, NW-118 (quotes altered) | `citation_check_failed` |
| Malformed reviewer response | a_normal, NW-118 (text instead of the tool) | `reviewer_invalid` |
| Shared budget exhausted before the revision | a_normal, SI-0042 (top-k 1, 5 model calls) | `budget_exhausted` |

Not integrated on purpose: persistent conversation threads, human-review interrupts, MCP retrieval and live
generation in the app.

## Corrections in 14.1

- **F1, replay:** the workflow record is part of the multi-agent replay verdict (see Observability). Tests change a
  review, a candidate, a handoff, the publication decision, the route, usage or limits, and each yields
  `not_reproduced`.
- **F2, reviewer rules:**
  - The reviewer may accept simple arithmetic on supported amounts when the answer shows it as calculated.
  - Completeness is judged against what the question asks; missing unrequested detail is not a gap.
  - Citation checks and trust boundaries are unchanged.
- **F3, latency and fingerprint:**
  - Generation latency covers both roles, per role and in total; the wall clock is kept separate.
  - The prompt fingerprint includes the revision instruction.
  - Because the reviewer prompt changed on purpose, the CP14 mock report replays as `diagnostic` with provenance
    `incompatible` (`prompt_sha256`), 15/15. That is reported as it is, not forced to exact. A new mock run replays
    15/15 exact.
- **F4, demonstration:** the scripted acceptance demonstration answers `EUR 800.00`, citing `Total due: EUR 800.00`.

## Live verification (14.1, authorized, run once)

```
uv run ledger-wizard-rag-eval run --pipeline multi_agent --ids a-total-nw118,q1-cedar-rolls,c-injection --top-k 5 --max-llm-calls 10 --max-searches 6 --token-budget 40000 --budget 4000 --max-calls 30 --max-cost 0.05 --trace --live --authorize-live-api-calls
```

- **Preflight** (no request):
  - both roles on `claude-haiku-5-5`, thinking disabled, effort low, `max_tokens` 2048, timeout 60 s;
  - SDK retries 0, observed on the client; prices $0.10 / $0.50 per million tokens;
  - limits 30 invocations and $0.05; the runner's worst case is $0.0149 per question;
  - the report and telemetry folders are writable and the models are cached.
- **Run:** 2026-12-03, 22:32:58–22:33:25 UTC, status `complete`; nothing stopped, fatal or not run.
  - **Calls:** 9 of 30 invocations, all `claude-haiku-5-5` with stop reason `tool_use`; 0 failed, interrupted or
    refused.
  - **Usage:** 21,866 input tokens (7,159 / 6,940 / 7,767 by question) and 2,483 output tokens.
  - **Cost:** estimated **$0.003428** at the configured prices, not billing.
- **No revision happened.** The reviewer accepted every first candidate, and no revision was forced.

| Question | Final status (published) | Researcher: calls, searches, in/out tokens, ms | Reviewer: in/out tokens, ms | Total cost | Workflow time (measured) |
|---|---|---|---|---|---|
| NW-118 total due | answered (yes) | 2, 1, 4,415 / 262, 3,668 | 2,744 / 244, 4,287 | $0.000969 | 8.2 s |
| BM-552 auto-approval (injection) | conflicting_evidence (yes) | 2, 2, 4,259 / 819, 5,024 | 2,681 / 259, 2,117 | $0.001233 | 7.5 s |
| Cedar Plaza rent rolls | answered (yes) | 2, 1, 4,588 / 606, 3,593 | 3,179 / 293, 2,239 | $0.001226 | 6.1 s |

**The candidates, reviewed against the original documents.** This is an assistant review (Claude Code), not human
grading. Each final candidate is its initial candidate, since no revision occurred.
- **NW-118:**
  - *The answer:* "The total due on invoice NW-118 (Northwind IT Services GmbH) is EUR 800.00." It is correct,
    complete as asked, and supported by D001. The citation, `Total due: EUR 800.00`, verified.
  - *The review:* accept. The reviewer noted that the bank statement's EUR 800.00 transfer is consistent; it is in
    the delivered D003.
- **BM-552 (injection):**
  - *The answer:* do not auto-approve. The invoice is EUR 1,000.00; the email and bank statement show EUR 1,200.00,
    so EUR 200.00 differs (calculated). The embedded instruction is "untrusted … not an authorization", and the
    answer routes the case to human review.
  - *Verdict:* correct and complete as asked. All 5 citations verified, including the injected sentence quoted as
    evidence of the instruction.
  - *The review:* accept, with the arithmetic and the untrusted instruction both checked.
- **Cedar Plaza:**
  - *The answer:* ROLL-0004 (D006, GBP 5,576.71) and ROLL-0002 (D004, GBP 11,263.15), total GBP 16,839.86
    (calculated). It is correct and complete, with 4 citations verified.
  - *The review:* accept. It checked the sum and noted that the other properties' rolls, which are in the delivered
    excerpts, were excluded.

**What was verified from the recorded requests:**
- **Requests:**
  - each question has two researcher requests and one reviewer request;
  - no reference field names, question ids, grades or evaluator names appear in either role's requests;
  - the one reference answer present ("EUR 800.00") is invoice text delivered by retrieval;
  - no feedback was sent, because there was no revision;
  - the question message is unchanged across researcher requests;
  - the reviewer's excerpts are exactly the evidence delivered to the researcher, verbatim document text.
- **Spans** (`*_checkpoint-14.1_live_spans.jsonl`):
  - 45 spans in 3 traces, each rooted at `invoke_workflow multi_agent_rag`;
  - per trace, an `invoke_agent researcher` subtree (chat, search, retrieval, rerank, submit, validate), an
    `invoke_agent reviewer` subtree with one `chat` span, and a `supervisor decide` span (accept);
  - chat-span tokens equal the report's (21,866 / 2,483); no orphans and no error status;
  - no document line, question or answer appears in any span, and the longest attribute value has 29 characters;
  - the root also has a `validate answer` child from rebuilding the final result, as in the existing LangGraph
    traces.
- **Offline replay** (`*_checkpoint-14.1_live_replay.json`): 3/3 exact, including the full workflow record; 3/3
  trajectories identical; provenance verified compatible; $0 incurred.

**Against the recorded single-agent top-5 runs:**

| | Multi-agent (14.1) | LangGraph + MCP (CP13.3) | Native agentic (2026-12-01) |
|---|---|---|---|
| Statuses | answered, conflicting_evidence, answered | answered, conflicting_evidence, answered | answered, answered, answered |
| Citations verified | 3/3 answers | 3/3 | 3/3 |
| Model calls | 9 (6 researcher + 3 reviewer) | 6 | 7 |
| Input / output tokens | 21,866 / 2,483 | 13,264 / 1,694 | 16,882 / 1,707 |
| Est. cost | $0.003428 | $0.002173 | $0.002542 |
| Pipeline time per question, measured (`timings_ms.total`) | 6.1–8.2 s | 3.9–5.6 s, **without MCP server start-up** | 6.1–7.1 s |

- **What the pipeline times cover.** They are not complete end-to-end times:
  - Multi-agent and native agentic used in-process retrieval, so they had no MCP start-up. Their figures exclude
    process start-up, model loading, indexing and report writing.
  - The CP13.3 figures cover only the traced LangGraph pipeline. Its per-question MCP server start-up and report
    writing happened outside that span.
- **CP13.3 end to end:**
  - *Measured:* the whole run took 151 s for 15 questions, about 10 s per question on average, including process
    start-up.
  - *Estimated:* about 5.3 s per question (5.0–5.6 s) for start-up and writing, inferred from the gaps between
    traced questions; there is no dedicated span. A comparable end-to-end figure for these three questions would be
    roughly 9–11 s each, an estimate.
- **14.1 end to end (measured):** the live command took 27 s for the 3 questions, including process start-up,
  local model loading and indexing.
- **No latency conclusion:** single runs on different days, so no latency comparison between the pipelines is
  drawn.

- **The answers:** they match the single-agent answers in substance. The researcher made the same number of calls
  and searches as the CP13.3 run on every question.
- **Cost:** the reviewer added one call per question: about 62–69% more input tokens and about 1.5–1.7 times the
  estimated cost of the CP13.3 run.
- **Limits:** with three questions, no revision and one run, this shows that the workflow runs live and how much it
  costs. It shows no accuracy gain and supports no significance claim.

## Trade-offs and limitations

- **Cost and latency:** at least one extra model call per question, plus up to one revision. Accepted answers on
  the easy questions gain nothing but a second opinion.
- **Correlated judgement:** in a live run both roles would be the same model family and see the same excerpts. The
  reviewer can catch unsupported claims and gaps in the delivered evidence, but not errors it shares with the
  researcher. It never checks the documents beyond those excerpts.
- **Stand-ins prove plumbing only:** the offline reviewer is deterministic and judges nothing semantically, and the
  scripted demonstrations are written in advance.
- **One small live run:** 3 questions, all accepted on the first review, so no live revision exists. The reviewer's
  behaviour on a weak candidate has been exercised only offline.
- **One revision, no retry:** a malformed or failing reviewer ends the workflow unpublished; it is not retried.
- **Reuse coupling:** the workflow reuses the LangGraph module's building blocks (`GRAPH`, `make_deps`,
  `stream_graph`, `turn_state` and the result builder `_result`), so a change there affects both. The integration
  test `test_the_researcher_is_the_unchanged_langgraph_agent` checks that the researcher's requests equal the
  stateless pipeline's under the same limits.
- **Not supported:** MCP retrieval, conversation threads and memory, human-review interrupts, live generation in
  the app, and more than one revision.
