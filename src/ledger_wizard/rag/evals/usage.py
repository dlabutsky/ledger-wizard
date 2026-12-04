"""Usage and cost accounting from recorded model exchanges (Checkpoints 13, 13.1 and 13.2).

The authoritative source for a question's usage is its recorded model exchanges (``model_calls``: one per logical
model invocation, holding the request and either the provider response, the error, or an ``interrupted`` marker).
A pipeline result's own usage counters are not used, because a response that a framework failed to convert
afterwards never reaches them.

Per question this distinguishes (each count is observed at the recording boundary unless stated otherwise):

* ``logical_invocations``: recorded client requests (what the pipeline asked for);
* ``provider_responses``: invocations that returned a provider response. Its usage is counted, also when the
  pipeline failed to process it afterwards (``conversion_failures``, i.e. post-response failures). A response
  without a usage block is counted in ``responses_without_usage``: its usage is unknown, not zero;
* ``failed_requests``: invocations that raised (timeout, provider error): usage unknown, never invented;
* ``interrupted_requests``: invocations cut off in flight (e.g. KeyboardInterrupt): they may have reached the
  provider, so their usage is unknown too;
* ``refused_invocations``: invocations the invocation limit refused before they reached the client (never sent);
* ``usage_unknown_requests`` = failed + interrupted + responses without usage;
* ``derived_transport_attempts``: HTTP attempts are *never observed* here (SDK retries happen inside the client).
  They are derived as one per invocation only when SDK retries are known to be 0, observed on the client or, for
  older reports, configured; ``transport_basis`` says which. Otherwise None. The derived count is an upper bound: a
  request that failed before it was sent still counts. Stand-in models have no transport (0).

Execution kinds: ``live`` (usage incurred now), ``mock`` (scripted stand-in: zero usage), ``replay``/``recorded``
(usage of an earlier run, never counted as incurred again). Costs are estimates from the stated prices, rounded to
six decimals per question; a run total is the sum of the rounded question costs, so it can differ by about a
millionth of a dollar from price × total tokens. They are not billing.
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
    response, yet the result reports an API/integration failure. A refusal by the invocation limit is not one: the
    refused invocation was never sent, so the last recorded exchange is an earlier, processed response."""
    if not calls or "response" not in calls[-1]:
        return False
    failure = result.get("failure") or {}
    if failure.get("category") == "invocation_limit" or "InvocationLimitExceeded" in result.get("error", ""):
        return False
    if failure.get("stage") == "after_provider_response":
        return True
    if result.get("termination") == "api_error":
        return True
    return result.get("outcome") == "generation_failed" and bool(CONVERSION_ERROR.match(result.get("error", "")))


def transport_attempts(invocations: int, execution: str, transport: dict[str, Any] | None) -> tuple[Any, str]:
    """Derived HTTP attempts and how they are known (see the module docstring)."""
    if execution == "mock":
        return 0, "no transport: stand-in model"
    transport = transport or {}
    observed, configured = transport.get("sdk_max_retries"), transport.get("configured_sdk_max_retries")
    if observed == 0:
        return invocations, "derived (upper bound): SDK retries 0 observed on the client"
    if observed is None and configured == 0:
        return invocations, "derived (upper bound): SDK retries 0 configured; not observed on the client"
    return None, "unknown: SDK retries " + ("not recorded" if observed is None else f"= {observed}")


def question_usage(
    entry: dict[str, Any], prices: dict[str, float], execution: str, transport: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Usage of one recorded question (see the module docstring)."""
    calls = entry["model_calls"]
    responses = [c["response"] for c in calls if "response" in c]
    without_usage = sum(not isinstance(r.get("usage"), dict) for r in responses)
    usages = [r.get("usage") or {} for r in responses]
    input_tokens = sum(u.get("input_tokens") or 0 for u in usages)
    output_tokens = sum(u.get("output_tokens") or 0 for u in usages)
    failed = sum("error" in c for c in calls)
    interrupted = sum("response" not in c and "error" not in c for c in calls)  # marked, or cut off before marking
    attempts, basis = transport_attempts(len(calls), execution, transport)
    return {
        "execution": execution,
        "logical_invocations": len(calls),
        "provider_responses": len(responses),
        "failed_requests": failed,
        "interrupted_requests": interrupted,
        "refused_invocations": entry.get("refused_invocations", 0),
        "responses_without_usage": without_usage,
        "usage_unknown_requests": failed + interrupted + without_usage,
        "conversion_failures": int(conversion_failed(entry["result"], calls)),
        "derived_transport_attempts": attempts,
        "transport_basis": basis,
        "observed_http_attempts": None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "est_cost_usd": estimate_cost(input_tokens, output_tokens, prices),
        "incurred": execution == "live",
    }


def run_usage(per_question: list[dict[str, Any]], prices: dict[str, float]) -> dict[str, Any]:
    """Run totals as the sum of the questions (so they always reconcile), plus what was incurred now."""
    keys = (
        "logical_invocations",
        "provider_responses",
        "failed_requests",
        "interrupted_requests",
        "refused_invocations",
        "responses_without_usage",
        "usage_unknown_requests",
        "conversion_failures",
        "input_tokens",
        "output_tokens",
    )
    totals: dict[str, Any] = {k: sum(q[k] for q in per_question) for k in keys}
    attempts = [q["derived_transport_attempts"] for q in per_question]
    totals["derived_transport_attempts"] = None if None in attempts else sum(attempts)  # unknown if any is
    totals["observed_http_attempts"] = None
    totals["est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question), 6)
    totals["incurred_est_cost_usd"] = round(sum(q["est_cost_usd"] for q in per_question if q["incurred"]), 6)
    totals["prices"] = prices
    totals["note"] = (
        "estimated from the stated prices (sum of per-question costs rounded to 6 decimals), not "
        "provider billing; missing provider usage is unknown, not zero"
    )
    return totals


def recorded_transport(report: dict[str, Any]) -> dict[str, Any]:
    """The transport facts a report recorded. Reports before 13.1 recorded at most the configured SDK retries: they
    are returned as configured, never as observed."""
    if report.get("transport"):
        return report["transport"]
    generation = report["config"].get("generation")
    configured = report["config"].get("sdk_max_retries")
    if generation == "mock":
        return {"sdk_max_retries": None, "basis": "no transport: stand-in model"}
    if configured is None:
        return {"sdk_max_retries": None, "basis": "not recorded"}
    return {
        "sdk_max_retries": None,
        "configured_sdk_max_retries": configured,
        "basis": "configured in the report (the CLI passed it to the client); not observed",
    }
