"""``python -m ledger_wizard.mcp_retrieval ...`` (how hosts launch the server: ``... serve --scenario NAME``)."""

import sys

from ledger_wizard.mcp_retrieval.cli import main

sys.exit(main())
