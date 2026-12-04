# Limitations

The canonical list. Topic documents link here instead of repeating it.

## Evidence and evaluation

- **Small evidence base:**
  - 29 short synthetic documents and three FinBalance records;
  - 15 developer-written RAG questions and 49 retrieval queries;
  - one live run per configuration, so there is no run-to-run variance and no statistical significance.
- **No human grades.** Answer quality comes from AI assistant reviews and one LLM-judge run.
  - The evaluators share the developer-written references and the rubric, and three of the four are Claude models.
    Agreement between them is not proof of correctness.
  - 54 of the 60 judged answers are rated correct by everyone, so agreement figures rest on a handful of cases.
- **Saturated retrieval.** At top-k 5 a whole scenario usually fits in the context, so only the top-k 1 runs
  separate Standard from agentic RAG (12 answerable questions). Recall@5 is saturated for most queries.
- **Structural checks.** Citations and accounting evidence are checked structurally:
  - the chunk was delivered, and the quote occurs there verbatim;
  - a RAG quote needs at least 8 non-whitespace characters; an accounting quote, at least 12 normalised characters.

  This is a heuristic against trivially matching quotes, not semantic validation. A verified quote does not prove
  the claim it is attached to.
- **Replay proves reproduction, not quality.** Offline replay shows that current code reproduces recorded requests
  and results, nothing about how a model would answer today.
  - The seven accounting traces predate final-result snapshots, so their replay verifies execution only.
  - Native-to-LangGraph parity cannot detect a defect in the code both pipelines share.
- **Partial provenance.** Historical artifacts lack model revisions and scenario fingerprints, and a model name does
  not pin the provider-side version.
- **Accounting failure patterns.** The early untraced live runs showed three, now covered by offline regression tests:
  - a bank account description given instead of its code;
  - a normal receivable reported as an issue;
  - a contradiction linked to an independently supported entry.

  One baseline run failed safely, and one rerun held every entry for review.
- **Scripted stand-ins.** Mock models and scripted reviewers test plumbing, limits and routing, never reasoning or
  answer quality.

## Prompt injection

Document text reaches a model only inside tool results or a sources block, as JSON labelled untrusted. That keeps it
structurally apart from the instructions, but it does **not** prevent injection: a model can still act on what it
reads.

What limits the effect of injected text:
- **Read-only tools.** The RAG agents can only search and answer. The accounting agent can read and submit a
  proposal, but has no tool that approves or posts.
- **Code-owned decisions.** Statuses, posting, balances and publication come from code; model flags can only
  downgrade a status.
- **Scenario isolation, and citation checks against delivered evidence.**
- **Bounded calls, searches and tokens.**

The injected instruction in scenario C and the dataset's injection question were not acted on in the recorded runs.
That is one example in a few runs, not general resistance.

## Components

- **Accounting:**
  - plain-text input only (no PDF or OCR); numbers in `1,200.00` style;
  - bank closing balances recognised in two formats only;
  - no per-counterparty opening balances, so settling a prior-period invoice is flagged for review;
  - no VAT, FX, accruals or fixed assets;
  - approval of accounting entries in the UI is not built.
- **Retrieval:**
  - BM25 statistics are rebuilt from the scenario's chunks on every query (fine at this size);
  - an English-only tokenizer;
  - the reranker refuses inputs over 512 tokens rather than truncating;
  - a manual, Windows-oriented Qdrant setup with no container.
- **RAG:**
  - token budgets are rough character estimates and soft by one call;
  - every agentic call resends the whole conversation (no prompt caching);
  - repeated-search detection is exact, not semantic;
  - the agentic pipelines require `THINKING=disabled`, because they resend text and tool-use blocks only.
- **LangGraph:**
  - the adapter overrides the non-public `ChatAnthropic._create()`, so it is tied to the installed
    langchain-anthropic version;
  - live mode in the app records nothing;
  - traces show `validate answer` twice.
- **MCP:**
  - stdio only, one server process per question run, used only by the LangGraph pipeline;
  - unknown tool arguments are ignored;
  - the client verifies excerpt text but cannot detect a server returning other genuine chunks;
  - external hosts get raw search without the host-side evidence rules, and are untested.
- **Memory and human review:**
  - a single-user, single-process demo with an in-process lock only;
  - a trusted, unencrypted SQLite file; deletion is logical;
  - live turns send the question, history and excerpts to the provider;
  - memory is the last 4 answered turns;
  - a state-format change makes old threads unusable.
- **Multi-agent review:**
  - at least one extra model call per question;
  - one revision at most;
  - both roles share the model family and the excerpts, so their errors can be correlated;
  - no live revision has occurred, and the reviewer's handling of a weak candidate is exercised only offline;
  - no MCP, memory or review integration.
- **Evaluation machinery:**
  - SDK-internal retries are not observable, so live evaluation requires retries 0;
  - a response without usage has unknown usage;
  - costs are estimates, rounded per question;
  - persistence survives the failures the code observes, not every crash.
- **Tracing:**
  - opt-in and local only;
  - GenAI conventions are at *Development* status;
  - MCP spans are host-side only;
  - the per-question MCP server start-up lies outside the traced pipeline span.
