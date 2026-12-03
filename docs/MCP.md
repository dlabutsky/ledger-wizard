# Model Context Protocol (MCP): retrieval as a separate server

Checkpoint 11 puts LedgerWizard's existing document retrieval behind a genuine MCP server and connects the LangGraph
Agentic RAG pipeline to it through the official Python SDK's client. MCP here is an alternative **retrieval
transport**, not a fourth RAG algorithm. Local, in-process retrieval stays the default.

## Roles

| Role | In this repository | Responsible for |
|---|---|---|
| **Host** | the LangGraph Agentic RAG pipeline (`ask_langgraph`), the `ledger-wizard-mcp ask` command and the Streamlit tab; or an external host such as Claude Code | the model, the conversation, execution budgets, pending/delivered evidence, the context budget, citation checks, answer submission |
| **Client** | `mcp_retrieval/client.py` (`McpRetrieval`, built on the SDK's `Client`) | launching the server, protocol negotiation, discovery, tool calls, **validating every result** before it can become evidence |
| **Server** | `mcp_retrieval/server.py` (built on the SDK's `MCPServer`) | read-only search over **one** configured scenario, plus scenario metadata and retrieval readiness |

```
LangGraph host ── search(query, doc_type) ──► McpRetrieval (client) ══ stdio (JSON-RPC) ══► MCP server (subprocess)
     │  evidence, budgets, citations            validates results                         retrieve(): Qdrant, BGE,
     └──────────── stay here                                                               BM25, RRF, reranker
```

The model-facing contracts do not change. The model still sees our strict `search_documents(query, doc_type)` and
`submit_answer` tools. The host translates each search into an MCP `tools/call`.

## Versions and transport

| | Version |
|---|---|
| MCP Python SDK | `mcp` 2.3.0 (plus `mcp-types` 2.3.0); added with `uv add mcp` |
| Protocol revision negotiated | **2026-07-28** (`client.protocol_version`) |
| Transport | **stdio**: the client launches the server as a subprocess and speaks JSON-RPC over its stdin/stdout. No network listener. |

- **Negotiation:** at protocol 2026-07-28 there is no `initialize` handshake. The SDK's `Client` (default
  `mode="auto"`) sends one `server/discover` probe and reads the server's identity and capabilities from the
  answer. Our code never writes JSON-RPC by hand.
- **Packages added:** the SDK pulled in `cffi`, `cryptography`, `pycparser`, `pyjwt`, `pywin32` and
  `sse-starlette`. No existing package changed version (Python 3.14, Pydantic 2.14, `anthropic` 2.14).

## What the server exposes

- **Tool `search_documents`**
  - **Input:** `query` (1–500 characters) and an optional `doc_type`, which must be one of the scenario's types.
    Nothing else.
  - **Output:** the typed `SearchResult` (`mcp_retrieval/contract.py`). The SDK publishes it as the tool's
    `output_schema`, validates every result against it, and returns it as `structured_content`; the JSON text in
    `content` is for models.
  - **Result fields:**
    - scenario, query and filter;
    - the retrieval configuration in force;
    - per hit: scenario, document and chunk identity, document type, the original chunk text, character offsets,
      final rank and score, dense/BM25/RRF/rerank ranks and scores, and the retriever score;
    - diagnostics (notes) and timings.
  - **Annotations:** read-only, idempotent, closed-world. These are hints for hosts, **not** security enforcement.
- **Resource `ledgerwizard://scenario`** (JSON): the bound scenario's identity, title, document types, document
  list (IDs, types and file names; no text) and retrieval configuration.
- **Resource `ledgerwizard://retrieval/readiness`** (JSON): whether search can run now, meaning the settings are
  valid and the index is present, compatible and fresh. It reuses `search.preflight` and runs no query.
- **Errors:**
  - An invalid input, an unknown document type, a stale or incompatible index or a service failure returns a
    **tool error** (`is_error`, message in `content`).
  - A query without searchable lexical terms (BM25 only) returns one fixed, marked tool error,
    `[ledgerwizard:no-searchable-terms] the query has no searchable terms`.
    - **Recoverable case:** the client maps the *exact* SDK error text for this marker (and nothing else) back to
      `NoSearchableTermsError`, so it stays a property of the query.
    - **Everything else is infrastructure:** any other tool error is an infrastructure failure, including an error
      whose message merely contains similar words.
    - **Empty results:** an empty, successful search is a normal result with no hits.
  - An unknown resource URI is a **protocol error** (`MCPError`).
- **No prompt templates.** MCP prompts are user-selected message templates. Here the host already owns its
  prompts: the Agentic RAG system prompt is pinned and its hash is tested. A server-side prompt would add a second
  copy that could drift. The SDK still advertises an empty prompts capability.

## Configuration and trust boundaries

**Fixed at startup, by whoever launches the process:**
- **What is set:** scenario, mode, top-k, candidate depth, RRF k, reranking, and the index location (`memory`
  builds an in-memory index at startup; `qdrant` uses the local server's collection, read-only).
- **Enforced in code:** a tool call cannot change any of it. Arguments other than `query` and `doc_type` are
  ignored, and the unit tests show a `scenario` argument has no effect.
- **Scenario isolation is enforced on the server:**
  - every search is scoped to the bound scenario;
  - `retrieve` re-checks each hit;
  - the server refuses any hit from another scenario before returning.

**What the server does not expose:** writes, posting, approval, arbitrary file reads (only the two declared URIs
exist; others are "Unknown resource"), shell commands, collection or URL choice by the model, scenario switching,
API keys, evaluation references, traces or reports. It never reindexes the server collection and never downloads a
model.

**Which models a configuration needs.** `HF_HUB_OFFLINE=1` is set before any model code runs, and a missing
required cache stops the server with a clear message, without a download attempt.

| Configuration | Embedding model (cached) | Reranker (cached) |
|---|---|---|
| `--index memory` (any mode: the index is built at startup) | loaded | if reranking |
| `--index qdrant`, mode `dense` or `hybrid` (the query is embedded) | loaded | if reranking |
| `--index qdrant`, mode `bm25` | **not loaded**: only its name and dimension, from the class, for the index checks (as local retrieval does) | if reranking |

In Streamlit, the MCP backend's readiness follows exactly these requirements (`server.missing_models`), and the
app loads no local model for an MCP run.

**Launch and process boundaries:**
- `server_parameters()` launches the current interpreter with a fixed argument list (`python -m
  ledger_wizard.mcp_retrieval serve ...`), without a shell.
- The child gets the SDK's minimal environment plus `PYTHONIOENCODING`, `HF_HUB_OFFLINE` and, if set, the model
  cache path. **No API key.** The stdio integration test sets `ANTHROPIC_API_KEY` in the parent and verifies that
  it is absent in the server process.
- **Logging and model loading go to stderr;** stdout belongs to the protocol.
- **Timeouts:** every request (discovery, resource reads, tool calls) has a bounded read timeout (60 s by
  default). A server that hangs or dies ends the run as `retrieval_failed`.
- **Cleanup:** leaving the client's context closes the session and the SDK ends the subprocess (stdin closed,
  then terminated if needed). An interrupted connection attempt also closes the client's helper thread. Genuine
  stdio tests (Windows locally, Linux in CI) check that no server process remains after:
  - a normal run;
  - failed discovery, where the server never answers and the 3 s timeout expires;
  - a request timeout;
  - a failed question run (a stale index, or a configuration mismatch).

**What the host expects, checked before the first model call** (`McpRetrieval.preflight`; any failure means
zero model calls):
- **Expected configuration:** the host builds it from its own settings (`expected_config`: mode, top-k,
  candidates, RRF k, reranker model or none, embedding model, index mode) and launches the server from that same
  object (`server_parameters`). The server's self-description is compared against it field by field; it is never
  the reference.
- **Tool schemas:** the tool's input and output schemas are compared *structurally* (types, constraints, required
  fields, nesting; titles and descriptions ignored) with the contract. This catches an impostor whose field names
  are right but whose types or limits are not.
- **Scenario identity:** the scenario resource names the expected scenario, with its document types, and so does
  the readiness resource.
- **Readiness:** the server reports itself ready.
- **The run matches the backend (12.1):** before any model call, `ask_langgraph` and `ask_in_thread` compare the
  retrieval configuration the run reports (mode, top-k, candidates, RRF k, reranker) with the configuration the
  backend serves (`McpRetrieval.expected`), and refuse custom chunking or collections. A backend set up for top-k 1
  can never answer a run that advertises top-k 5. The `ask` CLI derives the run from the same configuration.
- **Host exceptions (12.1):** an exception the host raises inside `with McpRetrieval(...)` propagates unchanged
  (no `ExceptionGroup` from the SDK's task group). A cleanup failure is attached to it as a note, or raised on its
  own when there was no host error; the server process still ends (stdio test).

**What the client checks on every result**, before it can become evidence (`McpRetrieval._validate`). A failure is
an infrastructure failure: `retrieval_failed`, and a fatal stop in evaluation.
- the result validates against `SearchResult`:
  - no unknown fields;
  - no NaN or infinite scores or timings;
  - valid configuration values (a known mode, top-k ≤ candidates ≤ 50, positive RRF k, a known index mode);
  - chunk index ≥ 0, offsets ≥ 0, token count ≥ 1, rank ≥ 1;
- it is for the expected scenario, query and filter, under the **expected** configuration;
- the reported reranking matches the expected reranker;
- ranks run from 1 to n within top-k, and no chunk appears twice;
- every chunk belongs to a document of the scenario, matches its document type and filter, and has a consistent
  chunk ID;
- **each chunk's text equals the original document text at its offsets.** The host has the scenario's documents,
  so a tampered or misaligned excerpt is rejected.

**What MCP enforces and what stays application-owned:**
- **MCP and the SDK enforce:** message framing, version negotiation, the published input and output schemas,
  separation of tool errors from protocol errors, and subprocess lifecycle.
- **Application-owned:** everything that makes an answer trustworthy. That means scenario binding, validation of
  results, pending vs delivered evidence, deduplication, the cumulative evidence budget, call, retrieval and token
  limits, citation checks and the termination rules. MCP annotations and tool descriptions are advice to hosts,
  not controls.

## Local versus MCP retrieval in the agent

| | Local (default) | MCP |
|---|---|---|
| Where `retrieve()` runs | in the host process | in the server subprocess |
| Preflight before the first model call | `search.preflight` | tool contract, `ledgerwizard://scenario` identity and `ledgerwizard://retrieval/readiness` |
| On failure | `retrieval_failed`, no model call if the preflight fails | the same; **never** a silent fall-back to local retrieval |
| Visible in the result | `retrieval_backend: "local"` | `retrieval_backend: "mcp (stdio)"` and `backend_calls` (each tool call, status, chunks, ms) |

- **One shared code path:** both go through the same retrieval boundary, `agentic.Search = (query, doc_type) ->
  RetrievalResult`, which `execute_search` calls. Local retrieval is `agentic.local_search`; MCP is
  `McpRetrieval.search`.
- **One connection per question run:** `with McpRetrieval(...)` holds it for the whole run.
- **The async bridge:** the SDK client is async and the LangGraph nodes are synchronous, so the connection lives
  in an anyio blocking portal (one event loop on a helper thread) that closes with the `with` block.
- **Scope of the integration:** only the LangGraph pipeline uses MCP. Native Agentic RAG and Standard RAG are
  unchanged.

## Setup and demonstration (no LLM calls)

```
uv sync
uv run ledger-wizard-mcp demo --scenario a_normal --query "invoice NW-118 total due"
uv run ledger-wizard-mcp ask  --scenario fb_cov_pro_q1_0080 --top-k 1 --question "Which rent rolls are for Cedar Plaza, and what is the total rent across them?"
uv run ledger-wizard-mcp serve --scenario a_normal        # the bare stdio server, for an MCP host
```

- **`demo`** launches the server over stdio and walks through the protocol: negotiated protocol and capabilities,
  tool discovery with its input and output schemas, listing and reading both resources, a structured search
  call, a tool-level error, and closing.
- **`ask`** runs a complete mock-mode LangGraph question with retrieval through the server, and prints every MCP
  tool call.
- **In Streamlit:** choose **LangGraph Agentic RAG**, then **Retrieval backend: MCP server**. The server is
  launched for that run against the app's Qdrant collection.
- **Requirements:** the models the configuration needs (table above) must already be in the local cache (see
  [VECTOR_SEARCH_SETUP.md](VECTOR_SEARCH_SETUP.md)).

## Connecting an external host (example, not applied)

LedgerWizard does not modify any Claude configuration. Replace `<PATH_TO_REPO>` with your checkout path.

**Claude Code** (project scope, `.mcp.json` in your project):

```json
{
  "mcpServers": {
    "ledgerwizard": {
      "command": "uv",
      "args": ["--directory", "<PATH_TO_REPO>", "run", "ledger-wizard-mcp", "serve", "--scenario", "a_normal"]
    }
  }
}
```

or `claude mcp add --transport stdio ledgerwizard -- uv --directory <PATH_TO_REPO> run ledger-wizard-mcp serve
--scenario a_normal`.

**Claude Desktop:** the same `mcpServers` entry goes in `claude_desktop_config.json`.

**What the external host gets:**
- It discovers `search_documents` and the two resources, and can query the configured scenario directly. Its own
  model decides what to search.
- **None of LedgerWizard's agent loop is involved.** There are no execution budgets, no pending/delivered evidence
  accounting and no citation checks. The host gets raw, scenario-scoped search results with their source
  identity.
- **Not done at this checkpoint:** no external-host model call was made.

## Verified results (offline, no API calls)

- **In-memory protocol tests** (`tests/test_unit_mcp.py`, the SDK's `Client(server)`):
  - discovery and schemas, structured results, input validation, tool vs protocol errors;
  - scenario binding against extra arguments;
  - contract rejection of impostor servers and of malformed or out-of-scope results;
  - tool-error mapping, timeouts;
  - LangGraph integration, CLI, module entry point.

  The new modules are at 100% line and branch coverage.
- **Genuine stdio subprocess tests** (`tests/test_mcp_stdio.py`). These use the real `build_server` with fake
  embeddings, so they run in CI. They cover:
  - protocol 2026-07-28 negotiated, discovery and resources;
  - document-type filtering;
  - no API key in the child, and the process gone after closing;
  - MCP results equal to local retrieval on identical settings;
  - LangGraph behaviour identical with local and MCP retrieval (a simple question, and Cedar Plaza at top-k 1);
  - a stale index fails the preflight with **zero model calls**;
  - a server that dies or hangs mid-call ends the run with no fallback;
  - a server that cannot start means zero model calls.
- **Real-model smoke test:** the real `python -m ledger_wizard.mcp_retrieval serve`, with the cached BGE and
  cross-encoder models, returns exactly the local results. A LangGraph run behaves the same through it.
- **Recorded live responses** (Checkpoint 9.1 Agentic RAG, replayed through LangGraph with local vs MCP
  retrieval, real models, outbound network blocked):

  | Question (top-k) | Behaviour identical | Model requests identical | Answer as recorded |
  |---|---|---|---|
  | a-total-nw118 (5) | yes | yes | yes |
  | b-payment-kc (5) | yes | yes | yes |
  | q1-cedar-rolls (1) | yes | yes | yes |
  | a-outstanding-si0042 (1) | yes | yes | yes |

  - **Behaviour compared:** answer, status, citation verdicts, search trajectory, retrieved and delivered evidence,
    termination and counts.
  - **Timing, kept apart from behaviour:** starting the server takes about 4.5 s, mostly loading the models in
    the subprocess. Each MCP search then took about 0.1–0.5 s, against about 0.1–0.8 s for a whole local
    question.

  This shows the transport is behaviour-preserving on these questions. It says nothing about accuracy.

**Checkpoint 11.1 (review corrections), verified offline:**
- **Lifecycle:** no lifecycle defect was found in the normal paths. The one gap, an interrupted connection
  leaving the helper thread open, is fixed.
- **Tests:** all genuine stdio tests (12, including the four cleanup cases) and the real-model smoke test pass.
- **Comparisons:** the four recorded-question local-vs-MCP comparisons are unchanged: identical behaviour, model
  requests and answers.

## Limitations

- **Only LangGraph uses MCP.** Native Agentic RAG and Standard RAG use local retrieval only.
- **No connection reuse across questions:** every question run starts its own server process, which loads the
  models. A long-lived server would amortise this, but is not implemented, by design for now.
- **stdio only:** no remote deployment, Streamable HTTP or OAuth.
- **Unknown tool arguments are ignored by the SDK, not rejected.** They cannot change the bound configuration.
- **The host still trusts the launched server to retrieve correctly.** The checks catch malformed,
  inconsistent, misconfigured or out-of-scope answers, and tampered or misaligned excerpts, because the host has the
  documents. They do not re-run retrieval, so a server that returns *other genuine chunks* than a correct search
  would (a different ranking) goes unnoticed.
- **External hosts were not tested:** connecting from Claude Desktop or Claude Code has not been verified; only
  the configuration example is provided.
- **External hosts get raw search:** they get none of LedgerWizard's evidence accounting, budgets or citation
  checks.
