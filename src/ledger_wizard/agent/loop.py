"""The bounded, explicit agent loop.

    user task ─► model ─► tool_use? ─► execute tools ─► tool_results ─► model ...
                                 └─ accepted submit_proposal ─► stop (no extra call)

Termination: completed | unresolved | no_submission | max_iterations |
budget_exhausted | max_tokens | refusal | api_error | stopped:<reason>
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from ledger_wizard.agent.prompts import NUDGE, SYSTEM_PROMPT, task_message
from ledger_wizard.agent.tools import TOOL_SCHEMAS, Toolbox
from ledger_wizard.config import Settings
from ledger_wizard.domain import Proposal


class ModelClient(Protocol):
    model: str

    def create(self, *, system: str, messages: list, tools: list) -> Any: ...


class ToolCallRecord(BaseModel):
    iteration: int
    name: str
    input: dict[str, Any]
    output: str
    is_error: bool


class AgentRun(BaseModel):
    mode: str
    model: str
    termination: str = "running"
    accepted: bool = False  # an accepted submit_proposal ended the run
    iterations: int = 0
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    est_cost_usd: float = 0.0
    submit_rejections: int = 0
    tool_calls: list[ToolCallRecord] = []
    model_text: list[str] = []  # visible text the model wrote (not hidden reasoning)
    proposal: Proposal | None = None  # last parsed proposal (accepted or not)
    error: str = ""


def run_agent(client: ModelClient, toolbox: Toolbox, settings: Settings, mode: str) -> AgentRun:
    run = AgentRun(mode=mode, model=client.model)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": task_message(toolbox.context, toolbox.documents)}
    ]
    nudged = False

    while True:
        # Hard limits are checked before every API call.
        if run.iterations >= settings.max_iterations:
            run.termination = "max_iterations"
            break
        if run.input_tokens + run.output_tokens >= settings.token_budget:
            run.termination = "budget_exhausted"
            break

        run.iterations += 1
        try:
            response = client.create(system=SYSTEM_PROMPT, messages=messages, tools=TOOL_SCHEMAS)
        except Exception as exc:  # SDK already retries transient errors
            run.termination = "api_error"
            run.error = f"{type(exc).__name__}: {exc}"
            break

        run.api_calls += 1
        run.input_tokens += response.usage.input_tokens
        run.output_tokens += response.usage.output_tokens
        # Append the assistant turn verbatim (keeps tool_use ids and any thinking blocks intact).
        messages.append({"role": "assistant", "content": response.content})
        run.model_text += [b.text for b in response.content if b.type == "text" and b.text.strip()]

        if response.stop_reason == "tool_use":
            results, accepted = [], False
            for block in (b for b in response.content if b.type == "tool_use"):
                if accepted:  # final proposal already accepted: later calls are not executed
                    run.tool_calls.append(ToolCallRecord(
                        iteration=run.iterations, name=block.name, input=block.input,
                        output="not executed: a proposal was already accepted", is_error=True,
                    ))
                    continue
                outcome = toolbox.execute(block.name, block.input)
                run.tool_calls.append(
                    ToolCallRecord(
                        iteration=run.iterations,
                        name=block.name,
                        input=block.input,
                        output=outcome.content,
                        is_error=outcome.is_error,
                    )
                )
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": outcome.content,
                    "is_error": outcome.is_error,
                })
                if block.name == "submit_proposal":
                    accepted = accepted or outcome.accepted
                    run.submit_rejections += 0 if outcome.accepted else 1
            if accepted:
                run.termination, run.accepted = "completed", True
                break
            if run.submit_rejections > settings.max_submit_retries:
                run.termination = "unresolved"
                break
            messages.append({"role": "user", "content": results})  # all results in one message
            continue

        if response.stop_reason == "end_turn" and not nudged:
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
            continue

        run.termination = {
            "end_turn": "no_submission",
            "max_tokens": "max_tokens",
            "refusal": "refusal",
        }.get(response.stop_reason, f"stopped:{response.stop_reason}")
        break

    run.proposal = toolbox.accepted_proposal or toolbox.last_proposal
    run.est_cost_usd = settings.estimate_cost(run.input_tokens, run.output_tokens)
    return run
