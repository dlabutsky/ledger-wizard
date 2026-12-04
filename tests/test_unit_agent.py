"""Unit tests: agent tools, bounded loop (fake model client + fake toolbox), and LLM clients (SDK mocked)."""

import json
from unittest.mock import MagicMock

import anthropic
import pytest
from anthropic.types import Message
from conftest import good_proposal_dict, invoice_entry, payment_entry

from ledger_wizard.agent import tools
from ledger_wizard.agent.llm import LiveClient, ScriptedClient
from ledger_wizard.agent.loop import run_agent
from ledger_wizard.agent.prompts import NUDGE, SYSTEM_PROMPT
from ledger_wizard.agent.tools import TOOL_SCHEMAS, Toolbox, ToolOutcome
from ledger_wizard.config import Settings
from ledger_wizard.domain import Proposal

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- tools


def test_read_documents_returns_content_once(books):
    content, sent, err = tools.read_documents(books.documents, ["D001", "D001", "D404"], {"D002"})
    assert not err and sent == ["D001"]
    assert content.count("KC-2026-031") == 1
    assert '<doc id="D001">already provided above</doc>' in content
    assert 'unknown doc_id "D404"' in content


@pytest.mark.parametrize("ids", [[], ["D404", "D405"]])
def test_read_documents_error_when_nothing_valid(books, ids):
    content, sent, err = tools.read_documents(books.documents, ids, set())
    assert err and sent == [] and "<error>" in content


def test_read_documents_already_sent_is_not_an_error(books):
    content, sent, err = tools.read_documents(books.documents, ["D002"], {"D002"})
    assert not err and sent == [] and "already provided" in content


def test_get_accounting_context_lists_everything(books):
    text = tools.get_accounting_context(books.context)
    for part in (
        "company: Test GmbH; currency: EUR; period: 2026-01-01..2026-03-31",
        "1000 | Bank | bank",
        "1000 5000.00; 3000 -5000.00",
        "supplier_payment (settlement): ap / bank",
        "- One entry per economic event.",
    ):
        assert part in text


def test_submit_proposal_accepts_clean_proposal(books):
    r = tools.submit_proposal(books.context, books.documents, good_proposal_dict())
    assert r.accepted and r.content == "ACCEPTED. E1 validated; E2 validated"
    assert isinstance(r.proposal, Proposal) and not r.report.has_errors


def test_submit_proposal_accepts_empty_and_review_only(books):
    assert tools.submit_proposal(books.context, books.documents, {}).content == "ACCEPTED. no entries"
    r = tools.submit_proposal(books.context, books.documents, {"entries": [invoice_entry(confidence="low")]})
    assert r.accepted and "Review flags:\nE1 [agent]" in r.content


def test_submit_proposal_rejects_with_errors_and_review_flags(books):
    bad = invoice_entry(entry_id="E3", currency="USD")
    r = tools.submit_proposal(
        books.context,
        books.documents,
        {"entries": [bad, invoice_entry(entry_id="E4", confidence="low", document_ref="X")]},
    )
    assert not r.accepted and r.report is not None
    assert r.content.startswith("REJECTED. Fix these errors")
    errors, reviews = r.content.split("Review flags (no fix required):\n")
    assert "E3 [currency]" in errors and "E4 [agent] agent marked this entry low confidence" in reviews


def test_submit_proposal_rejects_errors_without_review_section(books):
    r = tools.submit_proposal(books.context, books.documents, {"entries": [invoice_entry(currency="USD")]})
    assert not r.accepted and "Review flags" not in r.content


@pytest.mark.parametrize(
    "account", ["Alpine Bank business current account (EUR)", "1000 Business current account (EUR)", "1000 ", "2000"]
)
def test_submit_proposal_rejects_bank_claim_without_exact_bank_code(books, account):
    """Live-run regression: descriptive account names in bank_balances must be rejected at submission."""
    raw = good_proposal_dict()
    raw["bank_balances"][0]["account"] = account
    r = tools.submit_proposal(books.context, books.documents, raw)
    assert not r.accepted and r.report.has_errors
    assert r.content == (
        "REJECTED. Fix these errors and resubmit the full proposal:\n"
        f'proposal [bank_balance] bank_balances[0].account "{account}" is not the code of a bank account. '
        'Use the exact account code only, not a name or description. Bank account codes: "1000" (Bank)'
    )
    assert [a.status.value for a in r.report.assessments] == ["validated", "validated"]  # entries unaffected


def test_submit_proposal_reports_proposal_level_warnings_as_review_flags(books):
    raw = good_proposal_dict()
    raw["issues"] = [{"kind": "other", "description": "x", "doc_ids": ["D404"], "entry_ids": []}]
    r = tools.submit_proposal(books.context, books.documents, raw)
    assert r.accepted
    assert r.content.endswith("Review flags:\nproposal [agent] issue references unknown document D404")


def test_tool_schemas_require_codes_and_explain_issue_semantics():
    submit = TOOL_SCHEMAS[2]["input_schema"]["properties"]
    bank_account = submit["bank_balances"]["items"]["properties"]["account"]["description"]
    line_account = submit["entries"]["items"]["properties"]["lines"]["items"]["properties"]["account"]["description"]
    for desc in (bank_account, line_account):
        assert "exact account code" in desc and "never the account name or a description" in desc
    issues = submit["issues"]["description"]
    assert "need human action" in issues
    assert all(s in issues for s in ("open receivables/payables", "partial payments", "documents that need no entry"))
    entry_ids = submit["issues"]["items"]["properties"]["entry_ids"]["description"]
    assert "own correctness is in doubt" in entry_ids and "Empty if the disputed transaction was omitted" in entry_ids
    assert "not in issues" in submit["summary"]["description"]


def test_system_prompt_clarifies_codes_and_issue_semantics():
    for rule in (
        "never an account name or description",
        "Issues are only for unresolved problems that need human action",
        "normal outstanding receivables or payables, correct partial payments",
        "Put such remarks in summary or explanation",
        "every listed entry is held back from the ledger",
        "If you omit the disputed transaction, leave entry_ids empty",
        "account = the bank account's code",
    ):
        assert rule in SYSTEM_PROMPT
    assert "1000" not in SYSTEM_PROMPT and "Alpine" not in SYSTEM_PROMPT  # no scenario-specific answers


def test_submit_proposal_reports_format_errors(books):
    r = tools.submit_proposal(books.context, books.documents, {"entries": [{"entry_id": "E1"}], "status": "ok"})
    assert not r.accepted and r.proposal is None
    assert r.content.startswith("REJECTED: invalid proposal format.")
    assert "status: Extra inputs are not permitted" in r.content


def test_toolbox_dispatch_and_state(books):
    tb = Toolbox(books.context, books.documents)
    out = tb.execute("read_documents", {"doc_ids": ["D001"]})
    assert not out.is_error and tb.sent_docs == {"D001"}
    assert "accounts" in tb.execute("get_accounting_context", {}).content

    rejected = tb.execute("submit_proposal", {"entries": [invoice_entry(currency="USD")]})
    assert rejected.is_error and not rejected.accepted
    assert tb.last_proposal is not None and tb.accepted_proposal is None

    bad_format = tb.execute("submit_proposal", {"entries": "nope"})
    assert bad_format.is_error and tb.last_proposal.entries[0].currency == "USD"  # unchanged by unparsable input

    ok = tb.execute("submit_proposal", good_proposal_dict())
    assert ok.accepted and not ok.is_error and tb.accepted_proposal is tb.last_proposal

    again = tb.execute("submit_proposal", good_proposal_dict())
    assert again.is_error and "already accepted" in again.content


def test_toolbox_unknown_tool_and_exceptions(books):
    tb = Toolbox(books.context, books.documents)
    assert tb.execute("delete_ledger", {}) == ToolOutcome("unknown tool delete_ledger", is_error=True)
    crash = tb.execute("read_documents", {"doc_ids": None})
    assert crash.is_error and crash.content.startswith("tool error: TypeError")


def test_tool_schemas_are_strict_closed_and_fully_required():
    def walk(schema):
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False
            assert sorted(schema["required"]) == sorted(schema["properties"])
            for sub in schema["properties"].values():
                walk(sub)
        if schema.get("type") == "array":
            walk(schema["items"])

    assert [t["name"] for t in TOOL_SCHEMAS] == ["read_documents", "get_accounting_context", "submit_proposal"]
    for t in TOOL_SCHEMAS:
        assert t["strict"] is True
        walk(t["input_schema"])


# ---------------------------------------------------------------------------- loop


def text(t):
    return {"type": "text", "text": t}


def call(name, input=None, id="t"):
    return {"type": "tool_use", "id": id, "name": name, "input": input or {}}


def reply(*content, stop="tool_use", tokens=(10, 2)):
    """A real SDK Message, as the live client returns."""
    return Message.model_validate(
        {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": "fake-model",
            "content": list(content),
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
        }
    )


class FakeClient:
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeToolbox:
    """Scripted tool outcomes; records executed calls."""

    def __init__(self, books, outcomes=None):
        self.context, self.documents = books.context, books.documents
        self.outcomes = outcomes or {}
        self.executed = []
        self.last_proposal = None
        self.accepted_proposal = None

    def execute(self, name, args):
        self.executed.append(name)
        out = self.outcomes.get(name, ToolOutcome("ok"))
        if isinstance(out, list):
            out = out.pop(0)
        if name == "submit_proposal":
            self.last_proposal = Proposal(summary=f"attempt {len(self.executed)}")
            if out.accepted:
                self.accepted_proposal = self.last_proposal
        return out


ACCEPT = ToolOutcome("ACCEPTED.", accepted=True)
REJECT = ToolOutcome("REJECTED.", is_error=True)
S = Settings(price_in_per_mtok=1.0, price_out_per_mtok=2.0)


def run(books, *replies, outcomes=None, settings=S):
    client, toolbox = FakeClient(*replies), FakeToolbox(books, outcomes)
    return run_agent(client, toolbox, settings, mode="mock"), client, toolbox


def test_loop_sends_prompt_task_and_tools(books):
    r, client, _ = run(books, reply(call("submit_proposal")), outcomes={"submit_proposal": ACCEPT})
    req = client.requests[0]
    assert req["system"] == SYSTEM_PROMPT and req["tools"] == TOOL_SCHEMAS
    assert req["messages"][0]["role"] == "user" and "D001 | supplier_invoice" in req["messages"][0]["content"]
    assert (r.mode, r.model) == ("mock", "fake-model")


def test_loop_completes_on_accepted_submit_and_accounts_usage(books):
    r, client, tb = run(
        books,
        reply(
            text("Reading."),
            text("  "),
            call("get_accounting_context", id="a"),
            call("read_documents", id="b"),
            tokens=(100, 10),
        ),
        reply(call("submit_proposal", id="c"), tokens=(200, 20)),
        outcomes={"submit_proposal": ACCEPT, "read_documents": ToolOutcome("bad", is_error=True)},
    )
    assert (r.termination, r.accepted, r.iterations, r.api_calls) == ("completed", True, 2, 2)
    assert (r.input_tokens, r.output_tokens, r.est_cost_usd) == (300, 30, S.estimate_cost(300, 30))
    assert r.model_text == ["Reading."]
    assert [(c.name, c.is_error, c.iteration) for c in r.tool_calls] == [
        ("get_accounting_context", False, 1),
        ("read_documents", True, 1),
        ("submit_proposal", False, 2),
    ]
    results = client.requests[1]["messages"][-1]
    assert results["role"] == "user"
    assert [(x["tool_use_id"], x["is_error"]) for x in results["content"]] == [("a", False), ("b", True)]
    assert r.proposal is tb.accepted_proposal


def test_loop_records_raw_responses_latency_and_timing(books):
    r, _, _ = run(
        books,
        reply(text("Reading."), call("read_documents", id="a"), tokens=(100, 10)),
        reply(call("submit_proposal", id="c"), tokens=(200, 20)),
        outcomes={"submit_proposal": ACCEPT},
    )
    assert [c.iteration for c in r.model_calls] == [1, 2]
    first = r.model_calls[0].response
    assert first["content"] == [
        {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "a", "name": "read_documents", "input": {}},
    ]
    assert first["stop_reason"] == "tool_use" and first["usage"]["input_tokens"] == 100
    assert r.model_calls[1].response["usage"]["output_tokens"] == 20
    assert all(c.latency_ms >= 0 for c in r.model_calls) and r.duration_ms >= 0
    assert r.started_at.endswith("+00:00")  # UTC ISO timestamp
    json.dumps(r.model_dump(mode="json"))  # the whole run is JSON-serializable for traces


def test_loop_records_no_model_call_for_api_error(books):
    r, _, _ = run(books, RuntimeError("boom"))
    assert r.model_calls == [] and r.termination == "api_error"


def test_loop_skips_calls_after_acceptance_in_same_response(books):
    r, _, tb = run(
        books,
        reply(call("submit_proposal", id="1"), call("submit_proposal", id="2"), call("read_documents", id="3")),
        outcomes={"submit_proposal": [ACCEPT, REJECT]},
    )
    assert tb.executed == ["submit_proposal"]
    assert [c.output.startswith("not executed") for c in r.tool_calls] == [False, True, True]
    assert r.termination == "completed" and r.submit_rejections == 0 and r.proposal.summary == "attempt 1"


def test_loop_rejection_then_acceptance_in_same_response(books):
    r, _, _ = run(
        books,
        reply(call("submit_proposal", id="1"), call("submit_proposal", id="2")),
        outcomes={"submit_proposal": [REJECT, ACCEPT]},
    )
    assert r.termination == "completed" and r.submit_rejections == 1


def test_loop_retry_limit_ends_unresolved_with_last_attempt(books):
    s = Settings(max_submit_retries=1)
    r, client, _ = run(
        books,
        reply(call("submit_proposal")),
        reply(call("submit_proposal")),
        reply(call("submit_proposal")),
        outcomes={"submit_proposal": [REJECT, REJECT, REJECT]},
        settings=s,
    )
    assert (r.termination, r.submit_rejections, r.api_calls) == ("unresolved", 2, 2)
    assert not r.accepted and r.proposal.summary == "attempt 2" and len(client.replies) == 1


def test_loop_iteration_limit(books):
    r, client, _ = run(books, *[reply(call("read_documents")) for _ in range(3)], settings=Settings(max_iterations=2))
    assert (r.termination, r.api_calls, r.iterations) == ("max_iterations", 2, 2) and len(client.replies) == 1


def test_loop_token_budget_checked_before_each_call(books):
    r, client, _ = run(
        books,
        reply(call("read_documents"), tokens=(90, 10)),
        reply(call("read_documents")),
        settings=Settings(token_budget=100),
    )
    assert (r.termination, r.api_calls) == ("budget_exhausted", 1) and len(client.replies) == 1


def test_loop_zero_budget_makes_no_call(books):
    r, client, _ = run(books, reply(call("read_documents")), settings=Settings(token_budget=0))
    assert (r.termination, r.api_calls, r.proposal) == ("budget_exhausted", 0, None)


def test_loop_api_error(books):
    r, _, _ = run(books, RuntimeError("boom"))
    assert (r.termination, r.error, r.api_calls, r.iterations) == ("api_error", "RuntimeError: boom", 0, 1)


def test_loop_nudges_once_then_stops(books):
    r, client, _ = run(books, reply(text("done"), stop="end_turn"), reply(text("still done"), stop="end_turn"))
    assert r.termination == "no_submission" and r.model_text == ["done", "still done"]
    assert client.requests[1]["messages"][-1] == {"role": "user", "content": NUDGE}


def test_loop_recovers_after_nudge(books):
    r, _, _ = run(books, reply(stop="end_turn"), reply(call("submit_proposal")), outcomes={"submit_proposal": ACCEPT})
    assert r.termination == "completed"


@pytest.mark.parametrize(
    "stop, termination", [("max_tokens", "max_tokens"), ("refusal", "refusal"), ("pause_turn", "stopped:pause_turn")]
)
def test_loop_other_stop_reasons(books, stop, termination):
    r, _, _ = run(books, reply(text("partial"), stop=stop))
    assert r.termination == termination and not r.accepted


# ------------------------------------------------------------------------- clients


def test_scripted_client_builds_sdk_messages_and_snapshots_requests():
    client = ScriptedClient(
        [
            {
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 4},
            },
            {"content": [{"type": "tool_use", "id": "t", "name": "read_documents", "input": {"doc_ids": []}}]},
        ]
    )
    messages = [{"role": "user", "content": "x"}]
    first = client.create(messages=messages, system="s")
    messages.append({"role": "assistant", "content": "later"})
    second = client.create(messages=messages)
    assert isinstance(first, Message) and first.id == "msg_mock_1" and first.model == "scripted-mock"
    assert first.stop_reason == "end_turn" and first.usage.output_tokens == 4
    assert second.stop_reason == "tool_use" and second.usage.input_tokens == 0
    assert second.content[0].name == "read_documents"
    assert len(client.requests[0]["messages"]) == 1 and client.requests[0]["system"] == "s"
    with pytest.raises(RuntimeError, match="exhausted"):
        client.create(messages=[])


def test_scripted_client_can_report_a_recorded_model():
    client = ScriptedClient([{"content": []}], model="claude-haiku-5-5")
    assert client.model == "claude-haiku-5-5" and client.create(messages=[]).model == "claude-haiku-5-5"


def test_scripted_client_from_file(tmp_path):
    path = tmp_path / "mock.json"
    path.write_text(json.dumps({"_note": "x", "responses": [{"content": []}]}), encoding="utf-8")
    assert ScriptedClient.from_file(path).create(messages=[]).content == []


@pytest.fixture
def sdk(monkeypatch):
    """Replace the SDK client class; LiveClient must not touch the network."""
    fake_cls = MagicMock(name="Anthropic")
    monkeypatch.setattr(anthropic, "Anthropic", fake_cls)
    return fake_cls


def test_live_client_request_with_thinking_disabled_and_low_effort(sdk):
    client = LiveClient(Settings(model="claude-haiku-5-5", max_tokens=2048))
    out = client.create(system="sys", messages=[{"role": "user", "content": "q"}], tools=TOOL_SCHEMAS)
    sdk.assert_called_once_with()
    sdk.return_value.messages.create.assert_called_once_with(
        model="claude-haiku-5-5",
        max_tokens=2048,
        system="sys",
        messages=[{"role": "user", "content": "q"}],
        tools=TOOL_SCHEMAS,
        thinking={"type": "disabled"},
        output_config={"effort": "low"},
    )
    assert out is sdk.return_value.messages.create.return_value and client.model == "claude-haiku-5-5"


def test_live_client_passes_explicit_timeout_and_retries_to_the_sdk(sdk):
    LiveClient(Settings(), timeout_s=60.0, max_retries=0)
    sdk.assert_called_once_with(timeout=60.0, max_retries=0)


def test_live_client_omits_optional_params(sdk):
    LiveClient(Settings(thinking="adaptive", effort="")).create(system="s", messages=[], tools=[])
    kwargs = sdk.return_value.messages.create.call_args.kwargs
    assert "thinking" not in kwargs and "output_config" not in kwargs


def test_live_client_propagates_sdk_errors(sdk):
    sdk.return_value.messages.create.side_effect = TimeoutError("slow")
    with pytest.raises(TimeoutError):
        LiveClient(Settings()).create(system="s", messages=[], tools=[])


def test_payment_entry_helper_is_valid(books):
    """Guard for the shared fixture: the canonical pair validates cleanly."""
    r = tools.submit_proposal(books.context, books.documents, {"entries": [invoice_entry(), payment_entry()]})
    assert r.accepted


def test_live_client_sends_between_tools_exactly_for_sonnet_5_5(sdk):
    """Claude Sonnet 5.5 rejects thinking 'disabled'; its thinking-off setting is sent verbatim."""
    client = LiveClient(Settings(model="claude-sonnet-5-5", thinking="between_tools", effort="medium", max_tokens=512))
    client.create(system="s", messages=[], tools=[])
    kwargs = sdk.return_value.messages.create.call_args.kwargs
    assert (kwargs["thinking"], kwargs["output_config"], kwargs["model"], kwargs["max_tokens"]) == (
        {"type": "between_tools"},
        {"effort": "medium"},
        "claude-sonnet-5-5",
        512,
    )
    assert "tool_choice" not in kwargs


def test_an_unknown_thinking_setting_is_refused_never_substituted(sdk):
    from ledger_wizard.agent.llm import THINKING_MODES, thinking_param

    with pytest.raises(ValueError, match="unknown THINKING setting 'off'; expected one of disabled, adaptive"):
        LiveClient(Settings(thinking="off"))
    sdk.assert_not_called()  # refused before any SDK client exists
    assert [thinking_param(m) for m in THINKING_MODES] == [{"type": "disabled"}, None, {"type": "between_tools"}]
