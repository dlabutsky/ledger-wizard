# Architecture guide

A visual tour of LedgerWizard in learning order. Start with the system diagram in the
[README](../README.md#architecture), then read these sections from top to bottom. Each section has one diagram, a
short explanation and the files to open next. The topic documents hold the details; this guide does not repeat them.

1. [Accounting agent workflow](#1-accounting-agent-workflow)
2. [Retrieval pipeline](#2-retrieval-pipeline)
3. [RAG pipeline comparison](#3-rag-pipeline-comparison)
4. [Memory and human-in-the-loop](#4-memory-and-human-in-the-loop)
5. [MCP integration](#5-mcp-integration)
6. [Evaluation, replay and observability](#6-evaluation-replay-and-observability)

Source paths below are relative to [`src/ledger_wizard/`](../src/ledger_wizard).

## Visual conventions

Every diagram uses the same shapes and colours:

```mermaid
flowchart LR
  A(["LLM decision"]):::llm
  B["Deterministic step"]:::det
  C{"Deterministic decision"}:::det
  D[("Persistent state")]:::store
  E[["Separate process or<br/>external service"]]:::ext
  F{{"Human decision"}}:::human
  G["Error or refusal path"]:::fail
  H["Presentation"]:::ui
  A ~~~ B ~~~ C ~~~ D
  E ~~~ F ~~~ G ~~~ H
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef ext fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-dasharray:5 3
  classDef human fill:#fef9c3,stroke:#ca8a04,color:#422006
  classDef fail fill:#fee2e2,stroke:#dc2626,color:#450a0a
  classDef ui fill:#f3f4f6,stroke:#6b7280,color:#111827
```

Purple boxes are the only places where a model chooses anything: tool calls, proposed entries, search queries, and
the status and citations of an answer. Blue is deterministic code: accounting entry statuses, posting, citation
verification, limits and publication gates. Dotted arrows carry context or records, not control.

## 1. Accounting agent workflow

```mermaid
flowchart TB
  S[("Scenario: documents, chart of accounts,<br/>opening balances, posting rules")]:::store --> L
  subgraph RUN["During the run: run_agent"]
    L{"limits<br/>left?"}:::det -- yes --> M(["Claude chooses<br/>tool calls"]):::llm
    M -- tool_use --> TB["Toolbox.execute"]:::det
    TB -- "read_documents,<br/>get_accounting_context" --> L
    TB -- submit_proposal --> V1{"validate():<br/>errors?"}:::det
    V1 -- "REJECTED,<br/>with findings" --> L
    V1 -- "rejected more than<br/>MAX_SUBMIT_RETRIES" --> STOP
    V1 -- ACCEPTED --> OK["completed"]:::det
    L -- "no: iterations or<br/>token budget used" --> STOP["stopped: max_iterations, budget_exhausted,<br/>api_error, refusal, max_tokens,<br/>no_submission or unresolved"]:::fail
    M -- "API error, refusal, cut off,<br/>or no submission after a nudge" --> STOP
  end
  subgraph AFTER["After the run: build_result"]
    RV["validate() again, from scratch:<br/>validated, needs_review or rejected"]:::det --> EL["post validated entries only"]:::det
    EL --> FS["general ledger, trial balance,<br/>profit and loss, balance sheet"]:::det
    RV --> BR["bank reconciliation:<br/>evidenced closing balance vs ledger"]:::det
    FS --> LS["ledger_status, PROVISIONAL: complete,<br/>partial, incomplete or unavailable"]:::ui
    BR --> LS
  end
  OK --> RV
  STOP -- "last proposal, if any" --> RV
  AFTER -. "live runs, if trace<br/>recording is on" .-> TR[("trace JSON<br/>~/.ledgerwizard/traces")]:::store
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef fail fill:#fee2e2,stroke:#dc2626,color:#450a0a
  classDef ui fill:#f3f4f6,stroke:#6b7280,color:#111827
```

The model only proposes. `submit_proposal` rejects a proposal with any error finding and returns the findings, so
the model can fix and resubmit (more than `MAX_SUBMIT_RETRIES` rejections end the run as `unresolved`); review
findings do not block acceptance. An accepted proposal ends the run without a further model call. After the loop, whatever the termination,
`build_result` validates the last proposal again from scratch and never trusts the agent-time result. Validation
covers structure, arithmetic, accounts, period, currency, posting rules, evidence quotes (located in the cited
document and containing the amount), duplicates at transaction level and open items. The model's own flags can only
downgrade a status. Only validated entries are posted; rejected entries never are. (`eligible_entries` would also
accept entries a human explicitly approved, but the app offers no such action.) The limits are configurable
(`MAX_ITERATIONS`, `TOKEN_BUDGET`, `MAX_SUBMIT_RETRIES`). The iteration limit is hard. The token budget is checked
before each call against the usage so far, so the call that crosses it still completes. Every stop has a named
termination.

Code:
- [`agent/loop.py`](../src/ledger_wizard/agent/loop.py): `run_agent`
- [`agent/tools.py`](../src/ledger_wizard/agent/tools.py): `Toolbox`, `read_documents`, `submit_proposal`
- [`accounting/validation.py`](../src/ledger_wizard/accounting/validation.py): `validate`, `eligible_entries`
- [`accounting/ledger.py`](../src/ledger_wizard/accounting/ledger.py) and
  [`accounting/statements.py`](../src/ledger_wizard/accounting/statements.py): `post`, `trial_balance`,
  `balance_sheet`, `bank_reconciliation`
- [`workflow.py`](../src/ledger_wizard/workflow.py): `run_scenario`, `build_result`

Details: [ACCOUNTING_AGENT.md](ACCOUNTING_AGENT.md).

## 2. Retrieval pipeline

```mermaid
flowchart TB
  subgraph IDX["Indexing: index_scenario"]
    direction LR
    D[("Scenario<br/>documents")]:::store --> CH["chunk_text<br/>256 tokens, 32 overlap,<br/>exact offsets"]:::det
    CH --> EM["BgeEmbedder<br/>bge-small-en-v1.5, 384 dims,<br/>local ONNX"]:::det
    EM --> UP["upsert points<br/>uuid5 ids, payload whitelist,<br/>index config, document hash"]:::det
  end
  IDX --> Q[("Qdrant collection")]:::store
  Q --> PF{"index current?"}:::det
  PF -- "no: not indexed,<br/>incompatible or stale" --> E1["refused,<br/>no results"]:::fail
  PF -- yes --> DN["dense: embed the query,<br/>filter by scenario (and doc type)"]:::det
  PF -- yes --> BM["BM25 over the scenario's<br/>chunks, accounting tokenizer"]:::det
  BM -- "no searchable terms" --> E2["BM25 mode: error<br/>hybrid: dense only"]:::fail
  DN -- "ranked list" --> F["hybrid: reciprocal rank fusion<br/>sum of 1 / (k + rank), k = 60"]:::det
  BM -- "ranked list" --> F
  F --> C["candidate set<br/>(default 20)"]:::det
  C --> RR["optional rerank: cross-encoder<br/>ms-marco-MiniLM-L-6-v2"]:::det
  RR --> K["final top-k (default 5):<br/>RankedHit with component ranks"]:::det
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef fail fill:#fee2e2,stroke:#dc2626,color:#450a0a
```

Chunks keep their exact character offsets, so every citation can be checked against the original document. Hybrid
search fuses ranks, never raw scores: cosine similarity and BM25 scores are on incomparable scales. Candidate depth
(default 20), the final top-k (default 5) and the RRF constant (default 60) are separate settings in
`RetrievalSettings`, and the cross-encoder reads only the candidate set. Every search
re-checks the index, and every hit must come from the queried scenario and from the current version of its document;
anything else raises instead of returning mixed data. Dense-only and BM25-only modes skip the fusion step.

Code:
- [`retrieval/chunking.py`](../src/ledger_wizard/retrieval/chunking.py): `chunk_text`, `ChunkingConfig`
- [`retrieval/embedding.py`](../src/ledger_wizard/retrieval/embedding.py): `BgeEmbedder`
- [`retrieval/store.py`](../src/ledger_wizard/retrieval/store.py): `index_scenario`, `require_current_index`,
  `search_documents`, `load_chunks`
- [`retrieval/lexical.py`](../src/ledger_wizard/retrieval/lexical.py): `bm25_search`, `tokenize`
- [`retrieval/search.py`](../src/ledger_wizard/retrieval/search.py): `retrieve`, `rrf_scores`, `RetrievalSettings`,
  `Retrieval`
- [`retrieval/rerank.py`](../src/ledger_wizard/retrieval/rerank.py): `CrossEncoderReranker`

Details: [RETRIEVAL.md](RETRIEVAL.md), [VECTOR_SEARCH_SETUP.md](VECTOR_SEARCH_SETUP.md).

## 3. RAG pipeline comparison

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 24, "rankSpacing": 36}}}%%
flowchart TB
  Q(["question"]):::ui --> DISP["dispatch.answer"]:::det
  subgraph MA["4 · Multi-agent review"]
    direction TB
    m1["research: the<br/>LangGraph graph"]:::det --> m2["check_citations"]:::det
    m2 --> m3(["reviewer:<br/>submit_review"]):::llm
    m3 --> m4{"supervisor<br/>decide()"}:::det
    m4 -- "revise<br/>(once)" --> m1
  end
  subgraph LG["3 · LangGraph"]
    direction TB
    g1{"check_limits"}:::det --> g2(["call_model"]):::llm
    g2 --> g3{"route_tool_calls"}:::det
    g3 -- searches --> g4["run_searches"]:::det
    g4 --> g1
    g3 -- answer --> g5["accept_answer"]:::det
  end
  subgraph NAT["2 · Native agentic"]
    direction TB
    n1{"limits<br/>left?"}:::det --> n2(["model: search<br/>or answer"]):::llm
    n2 -- search --> n3["execute_search"]:::det
    n3 --> n1
    n2 -- answer --> n4["validate_answer"]:::det
  end
  subgraph STD["1 · Standard RAG"]
    direction TB
    s1["retrieve(question)"]:::det --> s2["build_context"]:::det
    s2 --> s3{"source<br/>fits?"}:::det
    s3 -- no --> s4["insufficient_evidence<br/>no model call"]:::fail
    s3 -- yes --> s5(["one call: status,<br/>answer, citations"]):::llm
  end
  DISP --> m1
  DISP --> g1
  DISP --> n1
  DISP --> s1
  m4 -- "accepted: published<br/>held: no answer" --> FIN
  g5 --> FIN
  n4 --> FIN
  s5 --> FIN
  FIN["RagResult: the model's status and answer,<br/>with a structural citation verdict"]:::det
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef fail fill:#fee2e2,stroke:#dc2626,color:#450a0a
  classDef ui fill:#f3f4f6,stroke:#6b7280,color:#111827
```

Standalone SVG version: [diagrams/rag-pipelines.svg](diagrams/rag-pipelines.svg).

All four pipelines share retrieval, the `submit_answer` schema and the deterministic citation checks. In each, the
model proposes the answer status (`answered`, `insufficient_evidence`, `conflicting_evidence`) and the citations; code
only verifies the citations structurally against the evidence the model received. They differ in who writes the
search query, who controls the loop and whether anything gates publication:

| | Standard RAG | Native agentic | LangGraph | Multi-agent review |
|---|---|---|---|---|
| Search query written by | code (the question) | the model | the model | the researcher model |
| Model calls (configurable) | 1 (0 if nothing fits) | default 6 | default 6 | shared by both roles: 6 through `dispatch.answer`; `MultiAgentLimits` defaults to 10 when called directly |
| Control flow | straight line | Python `while` loop | `StateGraph` nodes and conditional edges | `StateGraph`: research, review, supervise |
| Shared code | `retrieve`, citation checks | reference implementation | reuses `execute_search`, `validate_answer`, `finalize` | reuses the LangGraph graph unchanged |
| Publication gate | none: the answer is returned with its citation verdict, even if citations failed | none (as Standard) | none when stateless; conversation threads publish only a passing verdict, optionally after human review | supervisor: a reviewer `accept` and citations that did not fail |

The agentic limits come from `AgentConfig` and are configurable defaults: 6 model calls and 5 executed searches
(hard), 30,000 API tokens (soft: checked before each call, so the call that crosses it completes) and 3,000 estimated
evidence tokens (hard on the estimate). Evidence in the agentic pipelines is cumulative, and it counts as delivered
only once a request carrying it has succeeded. A turn that both searches and answers is rejected as a whole. In the multi-agent workflow, the
reviewer's decision is advisory: `decide()` is a pure function that accepts only a reviewer `accept` of a candidate
whose citation check did not fail. Every other result is held and not published.

Code:
- [`rag/dispatch.py`](../src/ledger_wizard/rag/dispatch.py): `answer`
- [`rag/pipeline.py`](../src/ledger_wizard/rag/pipeline.py): `ask`
- [`rag/context.py`](../src/ledger_wizard/rag/context.py): `build_context`
- [`rag/citations.py`](../src/ledger_wizard/rag/citations.py): `check_citations`
- [`rag/agentic.py`](../src/ledger_wizard/rag/agentic.py): `ask_agentic`, `execute_search`, `validate_answer`,
  `finalize`
- [`rag/langgraph_agentic.py`](../src/ledger_wizard/rag/langgraph_agentic.py): `graph_builder`, `check_limits`,
  `call_model`, `route_tool_calls`, `run_searches`, `accept_answer`, `ask_langgraph`
- [`rag/multi_agent.py`](../src/ledger_wizard/rag/multi_agent.py): `build_graph`, `review`, `decide`, `supervise`,
  `ask_multi_agent`

Details: [RAG.md](RAG.md), [AGENTIC_RAG.md](AGENTIC_RAG.md), [LANGCHAIN_LANGGRAPH.md](LANGCHAIN_LANGGRAPH.md),
[MULTI_AGENT.md](MULTI_AGENT.md).

## 4. Memory and human-in-the-loop

```mermaid
flowchart TB
  U{{"User asks in a thread,<br/>naming the checkpoint they saw"}}:::human --> LK{"thread<br/>ok?"}:::det
  LK -- "no: busy, stale checkpoint<br/>or changed binding" --> E1["refused"]:::fail
  LK -- yes --> PF{"retrieval<br/>preflight ok?"}:::det
  PF -- no --> E2["failed: nothing recorded,<br/>no model call"]:::fail
  PF -- yes --> AG
  subgraph TURN["One turn: the conversation graph"]
    AG(["agent nodes of the LangGraph graph:<br/>the model searches and answers"]):::llm --> FZ["finalize: citation verdict"]:::det
    FZ --> RR["record_run: store the complete candidate"]:::det
    RR --> RQ{"review<br/>needed?"}:::det
    RQ -- "review mode and<br/>publishable" --> HR["human_review:<br/>interrupt(payload), turn pauses"]:::det
    RQ -- no --> PB{"publish"}:::det
    HR --> PB
  end
  HD{{"Reviewer approves or rejects:<br/>decide_review, Command(resume)"}}:::human --> HR
  PB -- "completed or approved" --> OK["published"]:::det
  PB -- "rejected or failed" --> NO["withheld, never remembered"]:::fail
  TURN -. "checkpoint after every node" .-> CK[("SQLite checkpoints<br/>restricted serializer, no pickle")]:::store
  OK -. "only if the outcome<br/>is answered" .-> H[("history: last 4 published answered<br/>pairs, at most 3,000 characters")]:::store
  H -. "next turn: context only, never evidence" .-> AG
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef human fill:#fef9c3,stroke:#ca8a04,color:#422006
  classDef fail fill:#fee2e2,stroke:#dc2626,color:#450a0a
```

The conversation graph is the stateless LangGraph agent plus three nodes: `record_run`, `human_review` and
`publish`. A thread is bound to one scenario and one configuration; a follow-up recomputes that binding and is
refused if anything changed. `record_run` stores the complete candidate, so a paused or restarted turn is restored
from the checkpoint, never recomputed. Resuming a review makes no model call and no search. A candidate is
publishable only if the model submitted an answer whose citations passed the structural check (or that cites nothing);
approval cannot make an unpublishable candidate publishable, because `publish` re-checks it. Only published answers
with the outcome `answered` enter memory; a published `insufficient_evidence` or `conflicting_evidence` answer does
not. Memory is bounded and
deterministic (no summarisation, no vectors), and it is given to the model as context only, never as citable
evidence.

Code:
- [`rag/conversation.py`](../src/ledger_wizard/rag/conversation.py): `ask_in_thread`, `decide_review`,
  `build_conversation_graph`, `record_run`, `route_review`, `human_review`, `publish`, `remember`,
  `history_block`, `thread_lock`, `strict_serde`
- [`rag/graph_state.py`](../src/ledger_wizard/rag/graph_state.py): JSON-compatible state conversion
- [`ui/conversation.py`](../src/ledger_wizard/ui/conversation.py): `render_conversation`

Details: [MEMORY_HITL.md](MEMORY_HITL.md).

## 5. MCP integration

```mermaid
sequenceDiagram
  autonumber
  box Host process (trusted)
    participant H as ask_langgraph
    participant C as McpRetrieval client
  end
  participant M as Claude (untrusted output)
  box Server subprocess (launched by the host)
    participant S as MCP server
    participant R as retrieve() and index
  end
  H->>C: expected_config, server_parameters
  C->>S: launch over stdio, initialize
  C->>S: read scenario and readiness, list tools
  C->>C: preflight: schemas, config = expected, ready
  alt preflight fails
    C-->>H: retrieval_failed
    Note over H: run ends, no model call
  else preflight passes
    H->>M: question and tools
    M-->>H: search_documents(query, doc_type)
    H->>C: search(query, doc_type)
    C->>S: call tool search_documents
    S->>R: retrieve with the startup settings
    R-->>S: ranked chunks
    S-->>C: SearchResult (structured)
    C->>C: validate every field and each chunk's text
    alt invalid result, timeout or transport error
      C-->>H: retrieval_failed, run ends
    else valid
      C-->>H: retrieved excerpts (pending)
      H->>M: next request carries the excerpts
      Note over H,M: delivered evidence only once this request succeeds
    end
  end
  H->>C: question finished
  C->>S: close, subprocess ends
```

The host decides everything infrastructural: the scenario, retrieval mode, top-k, candidates, reranking and index
are fixed when the server is launched. A tool call can only choose a query and an optional document type. The
client checks the server against the host's own expectation, never against the server's self-description, and
validates every result before its excerpts are sent to the model; they count as delivered evidence only once that
request succeeds. The server is read-only, stdio only and logs to stderr. One
connection serves one question; a paused conversation turn holds no server. The host still trusts the launched server
to search correctly: the checks catch malformed, inconsistent or out-of-scope results, not wrong but genuine chunks.

Code:
- [`mcp_retrieval/client.py`](../src/ledger_wizard/mcp_retrieval/client.py): `McpRetrieval`, `expected_config`,
  `server_parameters`
- [`mcp_retrieval/server.py`](../src/ledger_wizard/mcp_retrieval/server.py): `build_server`, `load_services`
- [`mcp_retrieval/contract.py`](../src/ledger_wizard/mcp_retrieval/contract.py): `RetrievalConfig`, `SearchResult`,
  `Readiness`
- [`rag/langgraph_agentic.py`](../src/ledger_wizard/rag/langgraph_agentic.py): `retrieval_preflight`,
  `backend_config_error`

Details: [MCP.md](MCP.md).

## 6. Evaluation, replay and observability

### Recording and replay

```mermaid
flowchart LR
  DS[("evaluation/<br/>rag_questions.json")]:::store -- "id, scenario,<br/>question only" --> RECORD
  subgraph RECORD["Record: run_evaluation"]
    direction TB
    ANS["dispatch.answer<br/>(any pipeline)"]:::det <--> RC["RecordingClient:<br/>exact request, raw<br/>response or error"]:::det
    RC <--> API[["Claude API (live)<br/>or stand-in (mock)"]]:::ext
  end
  RECORD --> REP[("report: model calls,<br/>results, usage,<br/>provenance manifest")]:::store
  REP --> GR["grade: references loaded<br/>after all generations"]:::det
  REP --> OFFLINE
  subgraph OFFLINE["Check offline: no API call"]
    direction TB
    RP["replay_report:<br/>exact or diagnostic"]:::det
    PM["compare_manifests:<br/>provenance verdict"]:::det
    PAR["parity_report: native agentic<br/>responses through LangGraph"]:::det
    TR[("accounting traces")]:::store --> RT["replay_trace"]:::det
    RP ~~~ PM ~~~ PAR ~~~ TR
  end
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef ext fill:#ffedd5,stroke:#ea580c,color:#431407,stroke-dasharray:5 3
```

Generation never sees reference answers: they are loaded only after every question has run. During an evaluation run,
the recorder keeps the exact request and the raw response of every model call of that run, including failed ones, so
usage comes from recorded exchanges and is never invented. Outside the evaluation runner, recording depends on the
mode: live accounting runs save a trace when trace recording is on (the default), conversation turns store their
candidate, and ordinary app or CLI questions are not recorded. Replay feeds those responses back with no API call. It is **exact** only if the
rebuilt request and the result are both unchanged, and **diagnostic** if the request differs. The provenance verdict
is reported next to it, not inside it. Parity runs a native agentic report's responses through the LangGraph graph and
compares behaviour separately from request serialisation. Accounting traces replay the same way through the current
tools and validation.

### Quality signals and tracing

```mermaid
flowchart LR
  REP[("recorded reports")]:::store --> CAND["candidates and fingerprints:<br/>report_candidates"]:::det
  HUM{{"human grades<br/>(supported; none recorded)"}}:::human --> AS
  AST(["AI assistant reviews, incl. the<br/>developer-side review"]):::llm --> AS
  JD(["LLM judge: judge_answer,<br/>explicit authorisation only"]):::llm --> AS
  CAND --> AS{"annotation sets:<br/>check_identity"}:::det
  AS --> AG["agreement, analyze_report:<br/>evaluators never merged"]:::det
  RUNS["pipelines, tools, retrieval,<br/>replays"]:::det -- spans --> TEL["telemetry: GenAI conventions,<br/>no prompts or content"]:::det
  TEL --> EXP[("in-memory or local<br/>JSON lines spans")]:::store
  EXP --> VIEW["ledger-wizard-observe,<br/>evaluation view"]:::ui
  AG --> VIEW
  classDef llm fill:#ede9fe,stroke:#7c3aed,color:#1e1b4b
  classDef det fill:#dbeafe,stroke:#2563eb,color:#0b1f4d
  classDef store fill:#dcfce7,stroke:#16a34a,color:#052e16
  classDef human fill:#fef9c3,stroke:#ca8a04,color:#422006
  classDef ui fill:#f3f4f6,stroke:#6b7280,color:#111827
```

Answer correctness is graded by annotation sets, never by the runner itself. Human grades, AI assistant reviews and
judge verdicts are separate evaluators and are compared, never merged. No human graded any recorded answer: the
original developer-side review was performed by an AI assistant (Claude Code), not a human evaluator. A set is tied to the exact report and
candidate it grades through SHA-256 fingerprints. A judge failure (`invalid_response`, `provider_failure`) is never
counted as a negative verdict. A human approval in the review workflow is a workflow decision, not a grade. Tracing is
off unless a local exporter is configured (`telemetry.configure`); without one, no span is recorded. Spans carry identifiers, counts, statuses, durations and usage only, and replays are labelled
as replays with recorded (not incurred) usage. Exporters are local only, and an exporter failure never changes a
result.

Code:
- [`rag/evaluation.py`](../src/ledger_wizard/rag/evaluation.py): `run_evaluation`, `run_question`,
  `RecordingClient`, `ReplayClient`, `replay_report`, `parity_report`
- [`rag/evals/`](../src/ledger_wizard/rag/evals): `usage.question_usage`, `metrics.grade`,
  `dataset.resolve_references`, `annotations.check_identity`, `annotations.agreement`, `judge.judge_answer`,
  `judge_runner.run_judge`, `analysis.analyze_report`
- [`provenance.py`](../src/ledger_wizard/provenance.py): `build_manifest`, `compare_manifests`
- [`workflow.py`](../src/ledger_wizard/workflow.py) and [`traces.py`](../src/ledger_wizard/traces.py):
  `replay_trace`, `build_trace`
- [`telemetry.py`](../src/ledger_wizard/telemetry.py): `configure`, `replaying`, `JsonlSpanExporter`;
  [`observability.py`](../src/ledger_wizard/observability.py): `main`

Details: [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md), [LIMITATIONS.md](LIMITATIONS.md).
