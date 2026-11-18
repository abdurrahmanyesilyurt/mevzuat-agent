"""Run configuration, model roles and prices. Stored per run so ``resume`` uses the same settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Effort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input: float
    output: float
    cache_write: float  # 5-minute cache writes
    cache_read: float


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    # cache rates for Haiku assume the usual 1.25x write / 0.1x read multipliers
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
}

# Models that accept the server-side refusal fallback (`fallbacks: "default"`).
FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def price(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"no price configured for model {model!r}") from None


class RoleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    effort: Effort
    max_tokens: int = Field(default=16000, ge=1024, le=16000)  # non-streaming calls stay at 16k
    max_turns: int = Field(ge=1, le=100)


class AgentConfig(BaseModel):
    """Everything that shapes a run. Defaults are the CLI defaults."""

    model_config = ConfigDict(extra="forbid")

    planner: RoleConfig = RoleConfig(model="claude-opus-5-5", effort="high", max_turns=3)
    worker: RoleConfig = RoleConfig(model="claude-sonnet-5-5", effort="medium", max_turns=12)
    reporter: RoleConfig = RoleConfig(model="claude-opus-5-5", effort="high", max_turns=4)

    max_parallel: int = Field(default=4, ge=1, le=32)
    max_tasks: int = Field(default=12, ge=1, le=30)

    budget_usd: float = Field(default=5.00, gt=0)
    budget_tokens: int = Field(default=4_000_000, gt=0)
    # Kept back from the sub-agents so the lead can still write the report when they run out.
    report_reserve_usd: float = Field(default=0.75, ge=0)

    max_tool_result_chars: int = Field(default=8000, ge=500)
    max_tool_calls_per_turn: int = Field(default=8, ge=1)
    search_k: int = Field(default=6, ge=1, le=10)
    no_progress_repeats: int = Field(default=3, ge=2)
    min_quote_chars: int = Field(default=20, ge=5)

    # Bounded exponential backoff on top of the SDK's own retries.
    sdk_max_retries: int = Field(default=2, ge=0)
    retry_attempts: int = Field(default=5, ge=1)
    retry_base_delay: float = Field(default=1.0, ge=0)
    retry_max_delay: float = Field(default=30.0, ge=0)

    rag_url: str = "http://127.0.0.1:8000"

    def role(self, name: str) -> RoleConfig:
        return {"planner": self.planner, "worker": self.worker, "reporter": self.reporter}[name]
