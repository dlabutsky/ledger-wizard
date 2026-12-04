"""Test-only launcher: the real LedgerWizard MCP server (``build_server``) over a genuine stdio transport, with an
in-memory Qdrant index and FakeEmbedder vectors so it needs no model download (CI-safe).

    python tests/mcp_stdio_server.py --scenario a_normal [--top-k 5] [--stale] [--slow] [--exit-on-search]

Failure switches for integration tests: ``--stale`` edits a document after indexing (the index is then stale),
``--slow`` makes every search sleep past the client timeout, ``--exit-on-search`` kills the process mid-call,
``--hang-on-start`` never answers discovery. ``--pid-file PATH`` records the process id first (cleanup tests).
A test-only resource ``test://process`` reports the process id and whether an API key reached the environment.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # conftest.FakeEmbedder

from conftest import FakeEmbedder  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from ledger_wizard.ingestion import load_scenario  # noqa: E402
from ledger_wizard.mcp_retrieval import server  # noqa: E402
from ledger_wizard.mcp_retrieval.contract import RetrievalConfig  # noqa: E402
from ledger_wizard.retrieval.store import index_scenario  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scenario", required=True)
p.add_argument("--top-k", type=int, default=5)
p.add_argument("--candidates", type=int, default=10)
p.add_argument("--stale", action="store_true")
p.add_argument("--slow", action="store_true")
p.add_argument("--exit-on-search", action="store_true")
p.add_argument("--hang-on-start", action="store_true")
p.add_argument("--pid-file")
args = p.parse_args()
if args.pid_file:
    Path(args.pid_file).write_text(str(os.getpid()), encoding="utf-8")
if args.hang_on_start:
    time.sleep(60)  # the client's discovery request times out first

scenario = load_scenario(args.scenario)
client, embedder = QdrantClient(":memory:"), FakeEmbedder(dim=1024)
index_scenario(client, embedder, scenario, payload_index=False)
if args.stale:
    scenario = scenario.model_copy(
        update={
            "documents": [
                d.model_copy(update={"text": d.text + " Amended."}) if i == 0 else d
                for i, d in enumerate(scenario.documents)
            ]
        }
    )
config = RetrievalConfig(
    mode="hybrid",
    top_k=args.top_k,
    candidates=args.candidates,
    rrf_k=60,
    reranker=None,
    embedding=embedder.model_name,
    index="memory",
)
if args.slow or args.exit_on_search:
    real_retrieve = server.retrieve

    def retrieve(*a, **k):
        if args.exit_on_search:
            os._exit(3)  # the server dies in the middle of a tool call
        time.sleep(5)
        return real_retrieve(*a, **k)

    server.retrieve = retrieve
mcp = server.build_server(server.Services(scenario, config, client, embedder, None))


@mcp.resource("test://process", mime_type="application/json")
def process() -> str:
    """Test-only diagnostics."""
    return json.dumps({"pid": os.getpid(), "anthropic_key_in_env": "ANTHROPIC_API_KEY" in os.environ})


mcp.run("stdio")
