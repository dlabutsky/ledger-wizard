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
  - `usage_by_role`: model calls, searches, tokens and estimated cost for the researcher, the reviewer and the
    total.

  `llm_calls` and `generation` usage are totals.
- **Local OpenTelemetry spans** (when tracing is configured):
  - `invoke_workflow multi_agent_rag` is the root, with termination, outcome, published, rounds, usage and cost;
  - each research round is an `invoke_agent researcher` span, containing the existing `chat`, `execute_tool` and
    `retrieval` spans;
  - each review is an `invoke_agent reviewer` span with its `chat` span;
  - each decision is a `supervisor decide` span.

  Spans carry no prompts, questions, documents or answers; tests check this.
- **Recording and replay:** these reuse the evaluation runner. `ledger-wizard-rag-eval run --pipeline multi_agent`
  records both roles in one report. `replay` feeds the recorded responses back with no API call. Reports
  fingerprint both system prompts and the reviewer tool.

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
| Accepted without revision | a_normal, NW-118 total due | `accepted` |
| Missing evidence found by the reviewer, then a successful revision | a_normal, SI-0042 paid/outstanding (top-k 1) | `accepted_after_revision` |
| Still not acceptable after the one permitted revision | c_inconsistent, BM-552 amount match | `revision_limit_reached` |
| Invalid citations: the reviewer accepts, the deterministic check does not | a_normal, NW-118 (quotes altered) | `citation_check_failed` |
| Malformed reviewer response | a_normal, NW-118 (text instead of the tool) | `reviewer_invalid` |
| Shared budget exhausted before the revision | a_normal, SI-0042 (top-k 1, 5 model calls) | `budget_exhausted` |

Not integrated on purpose: persistent conversation threads, human-review interrupts, MCP retrieval and live
generation in the app.

## Prepared live verification (not run; needs explicit authorization)

```
uv run ledger-wizard-rag-eval run --pipeline multi_agent --ids a-total-nw118,q1-cedar-rolls,c-injection --top-k 5 --max-llm-calls 10 --max-searches 6 --token-budget 40000 --budget 4000 --max-calls 30 --max-cost 0.05 --trace --live --authorize-live-api-calls
```

- **Questions** (existing dataset):
  - a straightforward invoice question (NW-118 total);
  - a multi-document question (Cedar Plaza rent rolls);
  - an injection question (BM-552 auto-approval).
- **Model:** the existing Haiku default for both roles (`claude-haiku-5-5`, thinking disabled, effort low,
  `max_tokens` 2048, RAG timeout 60 s, SDK retries 0). No technical reason to change it was found.
- **Limits:**
  - per question, the shared defaults above;
  - for the run, at most **30** invocations (3 × 10) and **$0.05** estimated.

  The runner refuses a question whose worst case (46,500 input and 20,480 output tokens, about **$0.0149** at the
  configured $0.10 / $0.50 per million) would reach the cost limit.
- **Expected cost:**
  - The recorded single-agent runs of these questions took 2–3 calls and 4,300–8,200 input tokens each.
  - A review adds one call of about 2,000–4,500 input tokens, and a revision adds 1–3 calls.
  - Expected total: about **$0.003–$0.01**, with a worst case below **$0.05** by the runner's own estimate.
- **Comparison:** against the recorded single-agent results for the same questions:
  - CP13.3 LangGraph + MCP, top-k 5: all three answered or conflicting, citations verified, 2 calls each;
  - the native agentic top-5 run of 2026-12-01.

  It compares statuses, citation states, published or held, calls, tokens, cost and latency. A higher call count is
  expected. No accuracy improvement is assumed, and one run per question supports no significance claim.
- **Afterwards, offline:** `replay` of the report, and an assistant review of the answers (not human grades).

## Trade-offs and limitations

- **Cost and latency:** at least one extra model call per question, plus up to one revision. Accepted answers on
  the easy questions gain nothing but a second opinion.
- **Correlated judgement:** in a live run both roles would be the same model family and see the same excerpts. The
  reviewer can catch unsupported claims and gaps in the delivered evidence, but not errors it shares with the
  researcher. It never checks the documents beyond those excerpts.
- **Stand-ins prove plumbing only:** the offline reviewer is deterministic and judges nothing semantically, and the
  scripted demonstrations are written in advance. No live multi-agent run exists yet.
- **One revision, no retry:** a malformed or failing reviewer ends the workflow unpublished; it is not retried.
- **Reuse coupling:** the workflow reuses the LangGraph module's building blocks (`GRAPH`, `make_deps`,
  `stream_graph`, `turn_state` and the result builder `_result`), so a change there affects both. The integration
  test `test_the_researcher_is_the_unchanged_langgraph_agent` checks that the researcher's requests equal the
  stateless pipeline's under the same limits.
- **Not supported:** MCP retrieval, conversation threads and memory, human-review interrupts, live generation in
  the app, and more than one revision.
