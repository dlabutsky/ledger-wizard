# Limitations

The full list; the README shows a summary.

- Live verification is one Haiku run per scenario (see the baseline above). The first untraced runs of A, B and C
  showed three failure patterns, now covered by offline regression tests (`tests/test_live_regressions.py`):
  - a bank account description given instead of its code; this is now rejected when the proposal is submitted
  - a normal receivable reported as an issue
  - a contradiction issue linked to an independently supported entry

  The deterministic guard stays: an issue that names an entry still holds that entry back from the ledger.
- The seven historical accounting traces predate final-result snapshots: their replay compares execution only,
  and their final-result comparison is reported as unavailable.
- Mock runs are scripted and do not react to tool results. They test the plumbing, not the reasoning.
- The token budget is checked before each call, so one response can overshoot it.
- Bank statement closing balances are recognised in exactly two formats:
  - our synthetic one: `Closing balance <date>: <amount>`
  - FinBalance's: `Closing Balance: $…` or `GBP …`, dated by a single `Date:` or `Document Date:` header in ISO or DD/MM/YYYY form, and checked against `Statement Currency:`

  Anything else, or anything ambiguous, is `unverified`.
- Input is plain text only; PDF and OCR are deferred. Number matching expects `1,200.00`-style formatting.
- There is no per-counterparty detail in opening balances, so settling a prior-period invoice is flagged for review.
- Retrieval: BM25 statistics are rebuilt from the scenario's indexed chunks on every query (fine for a few chunks,
  not for large corpora); the tokenizer is English-only with no stemming beyond plurals; the reranker refuses
  query + passage pairs above 512 tokens instead of truncating; evaluation is document-level on a small set.
- RAG: one small live baseline (15 questions, one run each, mostly whole-scenario contexts); the token budget is a
  rough character-based estimate; citation checks are structural, not semantic; partially overlapping chunks are
  sent whole, so shared text is paid for twice; Standard RAG makes one retrieval pass per question; answer
  correctness is graded by hand.
- Agentic RAG: one live comparison only (15 questions, one run per configuration); the offline stand-in is scripted
  and does not reason, so offline results show the mechanics, not answer quality. A strict schema still allows an
  empty citation list (seen once live); the citation check catches it. The API token budget is soft (one call can cross it). Every call resends the
  whole conversation, so tokens grow with each search (no prompt caching). Repeated-search detection is exact
  after normalising case and whitespace, not semantic. The model sees only excerpts, so a fact spread over chunks
  that were never retrieved stays unknown to it.
- LangGraph pipeline:
  - The adapter overrides the non-public `ChatAnthropic._create()`, so it is tied to the installed
    langchain-anthropic version. The lock and the adapter tests catch a break but do not remove the dependency.
  - Live mode in the app records nothing.
  - One live run per question so far (Checkpoint 10.2).
- MCP (see [MCP.md](MCP.md#limitations)):
  - stdio only;
  - only LangGraph uses it, with one server process per question run;
  - unknown tool arguments are ignored rather than rejected;
  - the client verifies excerpt text against the documents but cannot detect a server returning other genuine
    chunks;
  - external hosts get raw search without LedgerWizard's evidence checks.
- **Prompt injection:** delimiting and "untrusted data" labels do not prevent it. The controls limit what injected
  text can achieve; they do not make the system immune. See
  [prompt-injection boundaries](EVALUATION_METHODOLOGY.md#prompt-injection-what-the-controls-do-and-do-not-do).
- **Parity:** native/LangGraph parity cannot detect a defect in the code both pipelines share (`execute_search`,
  `validate_answer`, `finalize`). That code has its own deterministic behaviour tests.
- Evaluation and observability (see [EVALS_OBSERVABILITY.md](EVALS_OBSERVABILITY.md#limitations)):
  - **Grading:**
    - no human answer-quality grades exist; the recorded RAG question-runs need human grading;
    - the existing grades are AI assistant reviews by Claude Code and ChatGPT, kept apart, plus one live LLM judge
      run (13.4, Claude Sonnet 5.5, 60 verdicts, estimated $0.445724);
    - the CP12.2 approval is a workflow decision, not a grade;
    - judge quality is measured only as agreement with AI assistant reviews. Correctness agreement over the 60
      candidates is 57/60 unanimous across four evaluators, which is not proof of correctness. The evaluators share
      the references, the rubric and the questions, and three of the four are Claude models: the blind reviews make
      the procedures independent, not the model families;
    - transcribed reviews carry no candidate fingerprints, so their identity is partially verifiable;
    - ChatGPT's 9.2 review is represented only by its stated totals and four named cases (13.2). The later blind
      ChatGPT review of the 60 candidates is a separate evaluator, not a reconstruction of it;
    - the rubric leaves room on conflicting evidence, completeness for abstentions, prompt injection and partial
      answers; disagreements cluster there (EVALS_OBSERVABILITY.md);
    - no result is statistically significant (15 unique questions, one run per configuration), and this is not a
      production-grade evaluation.
  - **Historical provenance is partial:** model revisions, scenario fingerprints and some settings were not
    recorded before Checkpoint 13. A model name does not pin the provider-side model version. A model revision is
    recorded only from a single cached snapshot in the loader's cache.
  - **Standard RAG:** an exception after a successful response still propagates out of `ask()`. Evaluation records
    it as a failed question with its usage (13.1); the app shows the exception.
  - **SDK retries:** transport retries inside an SDK are not observable. Live evaluation requires retries 0 where
    the client exposes the setting; otherwise it records them as unobservable. Derived HTTP attempts are an upper
    bound, not wire-level counts.
  - **Provenance:** in a replay several manifest facts come from the recording itself (equal by construction); the
    independently checked ones are listed in EVALS_OBSERVABILITY.md. A cached model revision is a snapshot name, not
    a hash of the files.
  - **Usage:** a response without a usage block has unknown, not zero, usage; costs are rounded per question.
  - **Persistence:** reports survive observed failures (unusable destination, failed write, interruption), not every
    crash or storage fault.
  - **Judge runner:** one authorized live run (13.4). It records no per-call latency. Claude Sonnet 5.5 needs
    `THINKING=between_tools`, because it rejects `disabled`.
  - **Tracing:**
    - opt-in and local only;
    - the GenAI conventions have Development status;
    - MCP spans are host-side only, and the per-question MCP server start-up is outside the traced pipeline span
      (13.3: about 5.3 s per question against a 4.4 s mean pipeline);
    - LangGraph traces show `validate answer` twice (the result is rebuilt by `finalize`).
- Memory and human review (see [MEMORY_HITL.md](MEMORY_HITL.md#limitations)):
  - a single-user, single-process local demo: thread mutations are serialized by an in-process lock only (no
    cross-process coordination);
  - the SQLite checkpoint file is trusted, not encrypted, and is never pruned except by deleting a thread; deletion is
    logical (freed pages and journal files may still hold content);
  - during an authorized live turn the question, history block and excerpts go to the model provider; local
    storage does not mean nothing leaves the machine;
  - memory is a recency window of 4 answered turns;
  - a state-format change makes old threads unusable (no migration);
  - stateful mode has one minimal live run only (12.2: three questions in one conversation, all correct; the first
    answer already contained the follow-up amounts, and top-k 5 retrieved all five scenario documents).
- **Resolved deferred work:**
  - Checkpoint 11: the retrieval boundary `agentic.Search` separates retrieval from agent-owned state; see MCP.md.
  - Checkpoint 12: JSON-compatible graph state, SQLite persistence, interrupt/resume review, and per-run consent
    for the accounting agent; see MEMORY_HITL.md.
  - Checkpoint 13:
    - citation-verdict comparison in replay and parity;
    - provenance manifests;
    - usage-accounting reconciliation;
    - local tracing;
    - the evaluation module split;
    - final-result snapshots in accounting replay.

    See EVALS_OBSERVABILITY.md.
- Multi-agent review (see [MULTI_AGENT.md](MULTI_AGENT.md#trade-offs-and-limitations)):
  - one small authorized live run (14.1: 3 questions, all accepted on the first review, 9 calls, ~$0.0034); no
    live revision exists, so the reviewer's handling of a weak candidate is exercised only offline;
  - reviewer approval is a second model's opinion, not proof of correctness and not a human approval. Both roles
    share the model family and the excerpts, so their errors can be correlated;
  - at least one extra model call per question; one revision at most; no MCP, memory or human-review integration.
- Not built yet: human approval of accounting entries in the UI (RAG answers can be reviewed), a scenario CLI,
  document upload. Also out of scope: VAT, FX, accruals, fixed assets.
