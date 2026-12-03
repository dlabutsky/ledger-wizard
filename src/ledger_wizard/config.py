"""Runtime settings from environment / .env. Limits are never raised automatically."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    mode: str = "mock"  # "mock" (scripted responses, no API) or "live"
    model: str = "claude-haiku-5-5"
    thinking: str = "disabled"  # "disabled" | "adaptive" | "between_tools" (Claude Sonnet 5.5's thinking-off setting)
    effort: str = "low"
    max_tokens: int = 2048
    max_iterations: int = 10
    max_submit_retries: int = 2
    token_budget: int = 60_000
    price_in_per_mtok: float = 0.10
    price_out_per_mtok: float = 0.50
    record_traces: bool = True  # live runs only; written outside Git (see ledger_wizard.traces)
    # RAG live calls only (the accounting agent keeps the SDK defaults): one bounded attempt, no automatic retries.
    rag_timeout_s: float = 60.0
    rag_max_retries: int = 0

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> Settings:
        if env_file:
            load_dotenv(env_file, override=False)
        env = os.environ.get
        d = cls()
        return cls(
            mode=env("LEDGERWIZARD_MODE", d.mode),
            model=env("LEDGERWIZARD_MODEL", d.model),
            thinking=env("THINKING", d.thinking),
            effort=env("EFFORT", d.effort),
            max_tokens=int(env("MAX_TOKENS", d.max_tokens)),
            max_iterations=int(env("MAX_ITERATIONS", d.max_iterations)),
            max_submit_retries=int(env("MAX_SUBMIT_RETRIES", d.max_submit_retries)),
            token_budget=int(env("TOKEN_BUDGET", d.token_budget)),
            price_in_per_mtok=float(env("PRICE_IN_PER_MTOK", d.price_in_per_mtok)),
            price_out_per_mtok=float(env("PRICE_OUT_PER_MTOK", d.price_out_per_mtok)),
            record_traces=env("RECORD_TRACES", "1").strip().lower() not in ("0", "false", "no", "off"),
            rag_timeout_s=float(env("RAG_TIMEOUT_S", d.rag_timeout_s)),
            rag_max_retries=int(env("RAG_MAX_RETRIES", d.rag_max_retries)),
        )

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens * self.price_in_per_mtok + output_tokens * self.price_out_per_mtok) / 1e6, 6
        )
