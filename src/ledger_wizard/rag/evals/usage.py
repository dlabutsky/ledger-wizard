"""Usage and cost accounting from recorded model exchanges (Checkpoint 13).

The authoritative source for a question's usage is its recorded model exchanges (``model_calls``: one per logical
model invocation, holding the request and either the provider response or the error). A pipeline result's own
usage counters are not used, because a response that a framework failed to convert afterwards never reaches them.

Per question this distinguishes:

* ``logical_invocations``: recorded client requests (what the pipeline asked for). Observed.
* ``provider_responses``: invocations that returned a provider response (its usage is counted, also when the
  pipeline failed to process it afterwards: ``conversion_failures``, i.e. post-response failures). Observed.
* ``failed_requests``: invocations that raised (timeout, provider error); their usage is unknown and never invented.
* ``transport_attempts``: HTTP attempts are *never observed* here (SDK retries happen inside the client). They are
  derived as one per invocation only when the run's SDK retries are known to be 0 (``transport_basis`` says how
  that is known); otherwise None. Stand-in models have no transport (0).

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
    conversion, or an exception that escaped the pipeline after the response): the last recorded exchange holds a
    response, yet the result reports an API/integration failure."""
    if not calls or "response" not in calls[-1]:
        return False
    if (result.get("failure") or {}).get("stage") == "after_provider_response":
        return True
    if result.get("termination") == "api_error":
        return True
    return result.get("outcome") == "generation_failed" and bool(CONVERSION_ERROR.match(result.get("error", "")))


def transport_attempts(invocations: int, execution: str, transport: dict[str, Any] | None) -> tuple[Any, str]:
    """Derived HTTP attempts and how they are known (see the module docstring)."""
    if execution == "mock":
        return 0, "no transport: stand-in model"
    if transport and transport.get("sdk_max_retries") == 0:
        return invocations, f"derived: SDK retries 0 ({transport.get('basis', 'basis not stated')})"
    return None, "unknown: SDK retries " + ("not recorded" if not transport or transport.get("sdk_max_retries")
                                            is None else f"= {transport['sdk_max_retries']}")


def question_usage(entry: dict[str, Any], prices: dict[str, float], execution: str,
                   transport: dict[str, Any] | None = None) -> dict[str, Any]:
    """Usage of one recorded question (see the module docstring)."""
    calls = entry["model_calls"]
    responses = [c["response"] for c in calls if "response" in c]
    usages = [r.get("usage") or {} for r in responses]
    input_tokens = sum(u.get("input_tokens") or 0 for u in usages)
    output_tokens = sum(u.get("output_tokens") or 0 for u in usages)
    attempts, basis = transport_attempts(len(calls), execution, transport)
    return {
        "execution": execution, "logical_invocations": len(calls), "provider_responses": len(responses),
        "failed_requests": sum("error" in c for c in calls), "usage_unknown_requests": sum("error" in c for c in calls),
        "conversion_failures": int(conversion_failed(entry["result"], calls)),
        "transport_attempts": attempts, "transport_basis": basis, "transport_attempts_observable": False,
        "input_tokens": input_tokens, "output_tokens": output_tokens,
        "est_cost_usd": estimate_cost(input_tokens, output_tokens, prices),
        "incurred": execution == "live",
    }


def run_usage(per_question: list[dict[str, Any]], prices: dict[str, float]) -> dict[str, Any]:
    """Run totals as the sum of the questions (so they always reconcile), plus what was incurred now."""
    keys = ("logical_invocations", "provider_responses", "failed_requests", "usage_unknown_requests",
            "conversion_failures", "input_tokens", "output_tokens")
    totals: dict[str, Any] = {k: sum(q[k] for q in per_question) for k in keys}
    attempts = [q["transport_attempts"] for q in per_question]
    totals["transport_attempts"] = None if None in attempts else sum(attempts)  # unknown if any question's is
    totals["est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question), 6)
    totals["incurred_est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question if q["incurred"]), 6)
    totals["prices"] = prices
    totals["note"] = "estimated from the stated prices, not provider billing"
    return totals


def recorded_transport(report: dict[str, Any]) -> dict[str, Any]:
    """The transport facts a report recorded; for reports before 13.1 only the configured SDK retries (if any)."""
    if report.get("transport"):
        return report["transport"]
    generation = report["config"].get("generation")
    configured = report["config"].get("sdk_max_retries")
    if generation == "mock":
        return {"sdk_max_retries": None, "basis": "no transport: stand-in model"}
    if configured is None:
        return {"sdk_max_retries": None, "basis": "not recorded"}
    return {"sdk_max_retries": configured, "configured_sdk_max_retries": configured,
            "basis": "configured in the report (the CLI passed it to the client); not observed"}
