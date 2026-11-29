# LedgerWizard — project brief

**Vision.** An AI agent that builds an auditable accounting ledger from financial evidence:
documents → evidence → economic events → proposed journal entries → deterministic validation
and reconciliation → human review → provisional ledger → financial statements.
Long term: reconstruct a company's books from document collections and produce auditable
(quarterly) financial statements.

**Not** an invoice extractor, chatbot, or document Q&A tool. The hard part is between
documents: recognising that several documents describe one event, that a payment is partial,
or that documents contradict each other and nothing should be posted.

**Core principle.** The LLM interprets documents and proposes entries with verbatim evidence.
Deterministic Python owns all arithmetic, validation statuses, what enters the provisional
ledger, and all statements. Validation ≠ correctness; approval needs a human.

**MVP scope.** One synthetic company, EUR, accrual basis, one period (Q1 2026), predefined
chart of accounts and posting rules. Supplier/customer invoices and payments (incl. partial),
bank statements, AP/AR per counterparty, trial balance, balance sheet, P&L, bank
reconciliation. Three demo scenarios: A normal, B duplicate evidence, C inconsistent evidence.
One tool-using Claude agent (explicit loop, 3 tools), mock mode for offline development,
Streamlit UI. Cheapest model and strict token limits by default.

**Out of scope (MVP).** VAT, FX, fixed assets, inventory, complex accruals/revenue recognition,
consolidation, period close, OCR, RAG, multi-agent, frameworks (LangChain/LangGraph/MCP),
databases, deployment.

**Reference.** FinBalance (arXiv 2606.15949): multi-document accounting reconciliation
benchmark. Borrowed ideas: multi-document `doc_refs`, distractor documents, inconsistency
flagging, deterministic ledger replay. Lessons: LLM-reported statements diverge from replaying
their own entries; citations are often wrong; ledger feedback can suppress inconsistency
detection.

**Future direction.** MCP/LangGraph wrapping of the existing tools, OCR/PDF ingestion,
retrieval for large bundles, VAT/accruals, FX and multi-entity (domain changes), cash flow
and quarterly reporting, persistence + FastAPI, offline FinBalance evaluation.
