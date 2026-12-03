# LangChain and LangGraph Agentic RAG

The framework-based implementation of the same agent (Checkpoint 10), its offline parity verification and the minimal live verification (10.2). Moved from the README.


The native loop in `rag/agentic.py` stays the reference. `rag/langgraph_agentic.py` implements the same agent with
LangChain and LangGraph, as a third pipeline in the 💬 tab and in `ledger-wizard-rag-eval --pipeline langgraph`.
The aim is to show what the frameworks abstract, not to improve accuracy: same prompt, tools, limits, evidence
rules and model settings.

```mermaid
graph TD
  START --> check_limits
  check_limits -.limit hit.-> finalize
  check_limits -.ok.-> call_model
  call_model -.API error / max_tokens.-> finalize
  call_model -.no tool call.-> nudge
  call_model -.search + submit.-> reject_mixed_turn
  call_model -.submit_answer.-> accept_answer
  call_model -.search_documents.-> run_searches
  nudge -.-> check_limits
  reject_mixed_turn -.-> check_limits
  accept_answer -.invalid.-> check_limits
  accept_answer -.valid.-> finalize
  run_searches -.-> check_limits
  run_searches -.retrieval failed.-> finalize
  nudge -.second time.-> finalize
  finalize --> END
```

| Native loop (`agentic.py`) | LangGraph (`langgraph_agentic.py`) |
|---|---|
| local variables: `messages`, `pack`, `seen`, counters | typed `AgentState` (LangChain messages with `add_messages`, searches, delivered/pending evidence, counters, usage, termination), JSON-compatible since Checkpoint 12 so it can be checkpointed ([MEMORY_HITL.md](MEMORY_HITL.md)) |
| function arguments: scenario, client, embedder, reranker, limits | `GraphDeps` runtime context (`context=`), read-only |
| `while True` + `break` | nodes plus conditional edges; `finalize` → `END` |
| limit checks at the top of the loop | `check_limits` node |
| `client.create(...)` with Anthropic dicts | `call_model`: LCEL chain `ChatPromptTemplate | ChatAnthropic.bind_tools(TOOLS, strict=True)` |
| `if/elif` over the tool calls of a turn | `route_tool_calls` conditional edge → `nudge`, `reject_mixed_turn`, `accept_answer`, `run_searches` |
| tool results appended to the user message | `ToolMessage`s (status `error` → `is_error`) |

- **What LangChain abstracts:** message types (`SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`);
  conversion to and from the Anthropic request (`tool_calls`, `usage_metadata`, `response_metadata`); tool
  binding; Runnable/LCEL composition.
- **What LangGraph abstracts:** explicit state with reducers, nodes, conditional routing, a runtime context, a
  per-node event stream (`stream_mode="updates"`), a recursion limit, and a drawable graph (Mermaid source,
  generated locally).
- **What stays application code:** both pipelines call the same functions in `agentic.py`:
  - `execute_search` (argument validation, scenario-scoped retrieval with freshness and compatibility checks,
    repeated-query detection, search limits, deduplication, whole chunks, cumulative evidence budget, pending
    evidence);
  - `validate_answer`;
  - `finalize` (outcome, undelivered evidence, citation checks against delivered evidence only).

  The limits (6 calls, 5 retrievals, 30,000-token soft budget, 3,000-token evidence budget) are checked in
  `check_limits`; LangGraph's recursion limit is only a backstop. One turn's tool calls run sequentially in one
  node, so the cumulative evidence is never updated in parallel.
- **`create_agent` vs. explicit LangGraph:** LangChain's high-level `create_agent` builds a standard
  model→tools loop on LangGraph. It is quicker to write but hides the routing, so these rules would need
  middleware or custom tools:
  - rejecting mixed search-and-submit turns;
  - pending vs delivered evidence;
  - stopping before a further call once a limit is reached.

  This checkpoint uses explicit `StateGraph` orchestration and does not install the `langchain` package.
- **Model settings:** `ChatAnthropic` with the project's Haiku settings: thinking disabled, effort low
  (`output_config`), `max_tokens` 2048, 60 s timeout, `RAG_MAX_RETRIES` (0). The tool schemas and system prompt reach
  the request unchanged. Every request is checked against the expected options, so a dropped or changed option
  fails loudly.
- **Transport:** there are two paths, both kept.
  - **Project client path:** mock, replay and evaluation route ChatAnthropic's request step to a project
    `ModelClient`, so requests can be recorded and replayed. Live evaluation uses the native `LiveClient`
    (60 s timeout, no retries).
  - **ChatAnthropic SDK path:** in the UI's live mode, ChatAnthropic's own Anthropic SDK client sends the request.
  - LangSmith tracing is switched off for every run, and the LangSmith pytest plugin is disabled. Nothing is sent
    to LangChain services.
- **Adapter dependency:** `ProjectChatAnthropic` overrides `ChatAnthropic._create()`, a non-public method, to check
  the inference options and to swap the transport. This ties the adapter to the installed `langchain-anthropic`
  implementation. The locked versions and the adapter tests catch a breaking change, but they do not remove the
  dependency.
- **Malformed tool calls:** if LangChain reports `invalid_tool_calls`, the run ends as a generation failure
  (`invalid_tool_call`). No call of that turn runs, including any valid ones. The response's usage is still
  counted, and evidence its request carried still counts as delivered. The native loop is unchanged; it reads the
  SDK's tool-use blocks directly.
- **Request payload contract (10.3):** a request may carry only `system`, `messages`, `tools` and the expected
  inference options. Any other field (`temperature`, `metadata`, `tool_choice`, `stop_sequences`, ...) is refused
  before either transport sends anything. Otherwise ChatAnthropic's own transport would send it while a project
  `ModelClient` silently dropped it.
- **Retrieval preflight (10.3):** both agentic pipelines check the retrieval settings and the scenario's index
  (present, compatible, fresh) before the first model call, without running a query; LangGraph does it before the
  graph starts. A failure returns `retrieval_failed` with no model call. Every search still repeats the index
  checks. In evaluation, such an infrastructure failure, an API error or a model-integration failure stops the run
  and the whole comparison (`fatal`), and keeps the partial reports.
- **What parity cannot show:** both pipelines run the same `execute_search`, `validate_answer` and `finalize`, so
  native/LangGraph parity cannot reveal a defect in that shared code. Its own deterministic behaviour tests cover
  it (`tests/test_unit_agentic.py`).
- **Request differences (unavoidable):**
  - A resent `tool_use` block carries the `caller` field the API returned (`{"type": "direct"}`).
  - An assistant turn consisting of a single text block is resent as a plain string.
  - Key order differs.
  - LangChain's `input_tokens` would include prompt-cache tokens; we use no caching, so they are equal.
- **Streamlit:** the agentic view adds the graph (DOT rendered by Streamlit in the browser, executed nodes
  shaded), the node event table and the Mermaid source. Events are graph execution, not model reasoning.
- **Added dependencies:**
  - direct: `langchain-core` 1.8.5, `langchain-anthropic` 1.7.13, `langgraph` 1.2.25;
  - 15 transitive packages, including `langsmith` 0.16.4, `langgraph-checkpoint` 4.3.2, `langgraph-prebuilt` 1.1.3
    and `langgraph-sdk` 0.4.14.

  No existing package changed version (Python 3.14, `anthropic` 2.14.0, `pydantic` 2.14.4). The Standard and native
  Agentic RAG modules do not import the frameworks; the evaluation runner loads them only for `--pipeline langgraph`.

**Verified offline (no API call; outbound network blocked during the check):**
- The 30 recorded native live Agentic RAG questions (15 at top-k 5, 15 at top-k 1) were run through ChatAnthropic
  and the graph with `ledger-wizard-rag-eval parity <report>`. Behavioural parity was 30/30: answers, statuses,
  citation verdicts, every search (query, filter, status, hits, new, already-shown, omitted and undelivered
  evidence), delivered evidence, termination, and model and tool call counts.
- Request payloads (system, messages, tools, compared as parsed JSON, not as HTTP bytes): 0/30 structurally
  identical, 30/30 equal after documented normalization. The normalization removes only `caller: {"type":
  "direct"}` on resent `tool_use` blocks; any other `caller` value or extra field stays visible as a difference.
  The system prompt and tool schemas were structurally identical in every request.
- **Both transport paths were tested offline:**
  - The project client path is covered by the 30-question parity check, evaluation replay and the unit tests.
  - The ChatAnthropic SDK path is covered by an integration test (`tests/test_langgraph_transport.py`). It runs a
    full search-then-answer sequence through ChatAnthropic, the real Anthropic SDK client and its HTTP library
    (`httpx2`); only the network is replaced, by a mock transport inside the SDK's own HTTP client. It checks:
    - the system prompt, strict tool schemas and inference options;
    - the resent `tool_use` block with its `caller` field, and the tool result;
    - usage and stop reason;
    - the 60 s timeout and that a failure is not retried;
    - delivered evidence and citation checks.
  - **Verified live in Checkpoint 10.2 (below):** both paths, once each per question, against the real API.
- The native replay contract is unchanged: all four live reports still replay 60/60 exact.
- Unit tests run every graph path through both pipelines with the same script and require identical behaviour.
- Framework-based orchestration made the control flow visible and inspectable. It added three dependencies plus 15
  transitive packages, a second request serialization, and an adapter layer. It does not improve answer accuracy.

**Live verification (Checkpoint 10.2, one authorized run per question; reports outside Git).** All three runs used
`claude-haiku-5-5` with thinking disabled, effort low, `max_tokens` 2048, a 60 s timeout and no retries. Retrieval
was hybrid + rerank with 20 candidates, and the limits were 6 calls, 5 retrievals, 30,000 tokens and a 3,000-token
evidence budget per question.
- Runs 1–2 went through ChatAnthropic's own SDK transport, the path the app uses in live mode. Temporary hooks on
  ChatAnthropic's genuine HTTP client copied only the request and response bodies; headers and keys were never
  read or written. The hooks have since been removed.
- Run 3 used the recorded evaluation path.

| Run | Transport | Searches (query, filter) | Evidence delivered | Answer and citations | Calls | Tokens in/out | Est. cost | Latency |
|---|---|---|---|---|---|---|---|---|
| NW-118, top-k 5 | ChatAnthropic SDK | "invoice NW-118 total due", none | D001–D005 | EUR 800.00 (correct); 1/1 verified | 2 | 4,415 / 276 | $0.00058 | 4.6 s |
| Cedar Plaza, top-k 1 | ChatAnthropic SDK | "Cedar Plaza rent roll", rent_roll → D006; then "Property: Cedar Plaza Roll Number Total Rent", rent_roll → D004 | D006, D004 | ROLL-0004 GBP 5,576.71 + ROLL-0002 GBP 11,263.15 = GBP 16,839.86 (correct, marked calculated); 2/2 verified | 3 | 6,131 / 689 | $0.00096 | 6.9 s |
| SI-0042, top-k 5 | recorded evaluation (`LiveClient`) | "SI-0042" and "SI-0042 payment remittance outstanding balance" in one turn, none | D001–D005 (2nd search: all already shown) | EUR 3,000.00 invoice, EUR 1,200.00 paid 2026-03-28, EUR 1,800.00 outstanding (correct); 4/4 verified | 2 | 4,970 / 780 | $0.00089 | 6.5 s |

Totals: 7 API attempts and 7 successful responses (the limit was 18); about $0.0024 estimated (the limit was
$0.03). Each response reported model `claude-haiku-5-5` and ended as `submitted`, with no undelivered evidence.

What was checked in every request:
- Every request carried the expected options (thinking disabled, `output_config` effort low, `max_tokens` 2048);
  runs 1–2 show them in the captured bodies, and run 3's adapter checked them before `LiveClient` sent the call.
- The unchanged system prompt and both strict tool schemas.
- Tool results were sent as string `tool_result` blocks with `is_error: false` and the untrusted-data header.
- Resent assistant `tool_use` blocks kept `caller: {"type": "direct"}`. The API accepted them: this is the
  server-side check the offline tests could not make.

In Cedar Plaza the evidence accumulated across two sequential searches at top-k 1: the second search, after the
model had seen the first rent roll, found the other one. The graph events show the expected path:
`check_limits → call_model → run_searches → … → accept_answer → finalize`. Run 3's report replays offline exactly:
structurally identical request payloads, and the same answer, status, citation verdicts and search trajectory.
That is not a claim of identical HTTP bytes.

Remaining limitations:
- **Reporting:** if an API response succeeds but LangChain's response conversion fails, the report-level total
  cost counts the recorded response, while `grade()` still takes per-question tokens and cost from
  `result.generation`, which lacks that call. Reconciling usage accounting is deferred to Evals and Observability.
- **Scope:** one run per question cannot show variation. The app's live path records nothing by itself; the
  bodies above came from temporary hooks.
