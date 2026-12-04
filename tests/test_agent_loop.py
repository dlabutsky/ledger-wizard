"""Agent loop mechanics with scripted (mock) model responses. Tests plumbing, not reasoning."""

import json

import pytest
from conftest import load_expected

from ledger_wizard.agent.llm import ScriptedClient
from ledger_wizard.agent.loop import run_agent
from ledger_wizard.agent.tools import Toolbox
from ledger_wizard.config import Settings

SETTINGS = Settings()


def tool(name, input, id="t"):
    return {"type": "tool_use", "id": id, "name": name, "input": input}


def turn(*content, stop="tool_use", usage=(100, 10)):
    return {
        "content": list(content),
        "stop_reason": stop,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


def good_submit():
    proposal, _ = load_expected("b_duplicate")
    return json.loads(proposal.model_dump_json())


def bad_submit():
    raw = good_submit()
    raw["entries"][0]["lines"][0]["account"] = "9999"
    return raw


def run(scenario, *turns, settings=SETTINGS):
    client = ScriptedClient(list(turns))
    result = run_agent(client, Toolbox(scenario.context, scenario.documents), settings, mode="mock")
    return result, client


def test_happy_path_stops_right_after_accepted_submit(scenario_b):
    r, client = run(
        scenario_b,
        turn(tool("get_accounting_context", {}, "t1"), tool("read_documents", {"doc_ids": ["D001"]}, "t2")),
        turn(tool("submit_proposal", good_submit(), "t3")),
        turn({"type": "text", "text": "never reached"}, stop="end_turn"),
    )
    assert r.termination == "completed" and r.accepted
    assert r.api_calls == 2 and len(client._responses) == 1  # no extra model call
    assert [c.name for c in r.tool_calls] == ["get_accounting_context", "read_documents", "submit_proposal"]
    assert (r.input_tokens, r.output_tokens) == (200, 20)
    assert r.est_cost_usd == SETTINGS.estimate_cost(200, 20)
    # Both tool results of turn 1 went back in ONE user message, matched by id.
    results = client.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["t1", "t2"]


def test_rejection_feedback_then_revision(scenario_b):
    r, client = run(
        scenario_b,
        turn(tool("submit_proposal", bad_submit(), "t1")),
        turn(tool("submit_proposal", good_submit(), "t2")),
    )
    assert r.termination == "completed" and r.submit_rejections == 1
    feedback = client.requests[1]["messages"][-1]["content"][0]
    assert feedback["is_error"] and "unknown account 9999" in feedback["content"]


def test_retry_cap_ends_unresolved(scenario_b):
    r, _ = run(scenario_b, *[turn(tool("submit_proposal", bad_submit(), f"t{i}")) for i in range(5)])
    assert r.termination == "unresolved" and not r.accepted
    assert r.api_calls == SETTINGS.max_submit_retries + 1
    assert r.proposal is not None  # last attempt kept for display; workflow revalidates it


def test_tool_error_is_returned_to_model(scenario_b):
    r, client = run(
        scenario_b,
        turn(tool("read_documents", {"doc_ids": ["D404"]}, "t1")),
        turn(tool("submit_proposal", good_submit(), "t2")),
    )
    assert r.tool_calls[0].is_error and r.termination == "completed"
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_iteration_cap(scenario_b):
    s = Settings(max_iterations=3)
    r, _ = run(scenario_b, *[turn(tool("get_accounting_context", {}, f"t{i}")) for i in range(6)], settings=s)
    assert r.termination == "max_iterations" and r.api_calls == 3


def test_token_budget_stop(scenario_b):
    s = Settings(token_budget=1000)
    r, _ = run(
        scenario_b, *[turn(tool("get_accounting_context", {}, f"t{i}"), usage=(600, 10)) for i in range(5)], settings=s
    )
    assert r.termination == "budget_exhausted" and r.api_calls == 2


def test_end_turn_gets_one_nudge_then_stops(scenario_b):
    r, client = run(
        scenario_b,
        turn({"type": "text", "text": "Done."}, stop="end_turn"),
        turn({"type": "text", "text": "Still done."}, stop="end_turn"),
    )
    assert r.termination == "no_submission" and r.api_calls == 2 and r.proposal is None
    assert "submit_proposal" in client.requests[1]["messages"][-1]["content"]


def test_nudge_can_recover(scenario_b):
    r, _ = run(
        scenario_b,
        turn({"type": "text", "text": "Done."}, stop="end_turn"),
        turn(tool("submit_proposal", good_submit())),
    )
    assert r.termination == "completed"


def test_max_tokens_and_api_error(scenario_b):
    r, _ = run(scenario_b, turn({"type": "text", "text": "partial"}, stop="max_tokens"))
    assert r.termination == "max_tokens"
    r, _ = run(scenario_b)  # script empty -> client raises
    assert r.termination == "api_error" and "exhausted" in r.error


pytestmark = pytest.mark.integration
