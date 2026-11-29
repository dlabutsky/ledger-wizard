# FinBalance data notice

`data/scenarios/fb_*` contain three records from the **coverage** split of FinBalance:
"FinBalance: A Multi-Document Accounting Reconciliation Benchmark", https://github.com/Devansh1105/finbalance
(arXiv 2606.15949). FinBalance data is licensed **CC BY 4.0**; its code is Apache-2.0 (not used here).

- Source file: `data/coverage/records.jsonl` at commit `a1062b7b392eaf53311308c2f63cf748b68bb8cf`.
- Records: `COV_HEA_M1_0060`, `COV_PRO_M1_0075`, `COV_PRO_Q1_0080`. Selected because all their gold postings
  are supported by LedgerWizard (expense vs accounts payable, accounts receivable vs revenue), with no tax or FX.
- Changes: only model-visible fields were kept (`ledger_wizard.finbalance.split_record`): period, opening balance,
  allowed account names, currency code, and per document `doc_id`, `doc_type`, `title`, `date`, `ocr_text`.
  Document IDs and OCR text are unchanged. Document roles, asset paths and metadata were dropped.
- Gold answers (expected entries, balance sheet, inconsistency labels) are in `tests/expected/finbalance/` and are
  read by tests only.
- `mock_run.json` files are LedgerWizard's own scripted model responses, not part of FinBalance.
- Reproduce or verify: `uv run ledger-wizard-import-finbalance <records.jsonl> COV_HEA_M1_0060 COV_PRO_M1_0075
  COV_PRO_Q1_0080 --gold-dir tests/expected/finbalance [--check]`.
