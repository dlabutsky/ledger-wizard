"""Usage and cost accounting from recorded model exchanges (Checkpoint 13).

The authoritative source for a question's usage is its recorded model exchanges (``model_calls``: one per logical
model invocation, holding the request and either the provider response or the error). A pipeline result's own
usage counters are not used, because a response that a framework failed to convert afterwards never reaches them.

Per question this distinguishes:

* ``logical_invocations``: recorded model requests (what the pipeline asked for);
* ``provider_responses``: invocations that returned a provider response (its usage is counted, also when the
  pipeline failed to convert it afterwards: ``conversion_failures``);
* ``failed_requests``: invocations that raised (timeout, provider error); their usage is unknown and never invented;
* ``transport_attempts``: HTTP attempts. The project client sends each invocation with SDK retries 0 in evaluation,
  so attempts equal invocations, but retries inside an SDK are not observable from the recording; the field says
  so (``transport_attempts_observable``).

Execution kinds: ``live`` (usage incurred now), ``mock`` (scripted stand-in: zero usage), ``replay`` (recorded usage
of an earlier run, never counted as incurred again). Costs are estimates from the stated prices, not billing.
"""

from __future__ import annotations

import re
from typing import Any

CONVERSION_ERROR = re.compile(r"generation failed: [A-Za-z_.]*(Error|Exception)\b")


def estimate_cost(input_tokens: int, output_tokens: int, prices: dict[str, float]) -> float:
    return round((input_tokens * prices["input_per_mtok"] + output_tokens * prices["output_per_mtok"]) / 1e6, 6)


def report_prices(settings: dict[str, Any]) -> dict[str, float]:
    """The prices a report recorded (its ``settings``)."""
    return {"input_per_mtok": settings["price_in_per_mtok"], "output_per_mtok": settings["price_out_per_mtok"]}


def conversion_failed(result: dict[str, Any], calls: list[dict[str, Any]]) -> bool:
    """A provider response arrived but the pipeline failed with an exception afterwards (e.g. LangChain's response
    conversion): the last recorded exchange holds a response, yet the result reports an API/integration failure."""
    if not calls or "response" not in calls[-1]:
        return False
    if result.get("termination") == "api_error":
        return True
    return result.get("outcome") == "generation_failed" and bool(CONVERSION_ERROR.match(result.get("error", "")))


def question_usage(entry: dict[str, Any], prices: dict[str, float], execution: str) -> dict[str, Any]:
    """Usage of one recorded question (see the module docstring)."""
    calls = entry["model_calls"]
    responses = [c["response"] for c in calls if "response" in c]
    usages = [r.get("usage") or {} for r in responses]
    input_tokens = sum(u.get("input_tokens") or 0 for u in usages)
    output_tokens = sum(u.get("output_tokens") or 0 for u in usages)
    return {
        "execution": execution, "logical_invocations": len(calls), "provider_responses": len(responses),
        "failed_requests": sum("error" in c for c in calls), "usage_unknown_requests": sum("error" in c for c in calls),
        "conversion_failures": int(conversion_failed(entry["result"], calls)),
        "transport_attempts": len(calls), "transport_attempts_observable": False,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "est_cost_usd": estimate_cost(input_tokens, output_tokens, prices),
        "incurred": execution == "live",
    }


def run_usage(per_question: list[dict[str, Any]], prices: dict[str, float]) -> dict[str, Any]:
    """Run totals as the sum of the questions (so they always reconcile), plus what was incurred now."""
    keys = ("logical_invocations", "provider_responses", "failed_requests", "usage_unknown_requests",
            "conversion_failures", "transport_attempts", "input_tokens", "output_tokens")
    totals: dict[str, Any] = {k: sum(q[k] for q in per_question) for k in keys}
    totals["est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question), 6)
    totals["incurred_est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question if q["incurred"]), 6)
    totals["prices"] = prices
    totals["note"] = "estimated from the stated prices, not provider billing"
    return totals
