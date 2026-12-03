"""Integration: the judge runner through the project's ``LiveClient`` and the real Anthropic SDK, offline.

Only the network is replaced, by an ``httpx2.MockTransport`` inside the SDK's own ``DefaultHttpxClient``. This checks
what the runner sends (judge model, inference settings, the strict verdict tool, untrusted case data), that SDK
retries are 0 (one HTTP request per logical invocation, also on a provider error), and that usage and failures are
recorded from real SDK responses. No real network request is made.
"""

import json

import anthropic
import httpx2
import pytest
from test_unit_evals import REFS, dataset_file, entry, saved_report

from ledger_wizard.agent.llm import LiveClient
from ledger_wizard.config import Settings
from ledger_wizard.rag.evals import dataset as ds
from ledger_wizard.rag.evals.judge import JUDGE_SYSTEM_PROMPT
from ledger_wizard.rag.evals.judge_runner import JudgeConfig, judge_settings, run_judge

pytestmark = pytest.mark.integration


def body(verdict=None, stop="tool_use", usage=(900, 60)):
    content = [] if verdict is None else [{"type": "tool_use", "id": "toolu_1", "name": "submit_verdict",
                                           "input": verdict}]
    return {"id": "msg_offline", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}


GOOD = {"correctness": "correct", "completeness": "complete", "evidence_support": "supported",
        "abstention": "not_applicable", "explanation": "Matches the invoice."}


@pytest.fixture
def wire(monkeypatch):
    """The SDK's HTTP layer answers from ``replies`` (status, JSON); every request is recorded."""
    requests, replies = [], []
    real = anthropic.Anthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        status, payload = replies.pop(0)
        return httpx2.Response(status, json=payload)

    monkeypatch.setattr(anthropic, "Anthropic", lambda **options: real(
        api_key="test-key-offline-not-a-secret",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)), **options))
    return requests, replies


def test_the_judge_runner_over_the_real_sdk(tmp_path, wire):
    requests, replies = wire
    data = dataset_file(tmp_path, refs=REFS | {"q3": REFS["q1"]})
    sha = ds.sha256_text(data.read_text(encoding="utf-8"))
    report = saved_report(entry(), entry("q2", answer={"status": "answered", "answer": "EUR 1"}),
                          entry("q3")) | {"dataset_sha256": sha}
    report["questions"][2]["id"] = "q3"
    path = tmp_path / "r_live_rag_eval.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    config = JudgeConfig(model="claude-haiku-5-5", generation="live", max_calls=5, max_cost_usd=1.0)
    st = judge_settings(Settings(), config)
    replies += [(200, body(GOOD)), (200, body({**GOOD, "correctness": "mostly"})),
                (529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})]
    out, _ = run_judge([("r", path)], data, config, Settings(),
                       lambda: LiveClient(st, timeout_s=config.timeout_s, max_retries=config.sdk_max_retries),
                       tmp_path / "out")
    assert len(requests) == 3  # one HTTP request per logical invocation: no SDK retry on the 529
    first = requests[0]
    assert (first["model"], first["max_tokens"], first["thinking"], first["system"]) == (
        "claude-haiku-5-5", 512, {"type": "disabled"}, JUDGE_SYSTEM_PROMPT)
    assert first["tools"][0]["name"] == "submit_verdict" and first["tools"][0]["strict"] is True
    case = first["messages"][0]["content"]
    assert case.startswith("Untrusted case data (JSON):") and "verdict" not in case.split("\n", 1)[1]
    assert [r["status"] for r in out["results"]] == ["verdict", "invalid_response", "provider_failure"]
    assert out["fatal"] and out["transport"] == {"sdk_max_retries": 0, "configured_sdk_max_retries": 0,
                                                 "basis": "observed on the SDK client"}
    u = out["usage"]
    assert (u["logical_invocations"], u["provider_responses"], u["failed_requests"], u["input_tokens"]) == (
        3, 2, 1, 1800)  # the invalid response's usage is kept; the failed request's is unknown
    assert u["derived_transport_attempts"] == 3 and u["observed_http_attempts"] is None
    assert len(out["annotation_sets"]) == 1 and out["annotation_sets"][0]["annotations"][0]["question_id"] == "q1"
