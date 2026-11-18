"""Token and USD budgets, enforced before every model call.

Each call first *reserves* its worst case (estimated input at the full input price plus ``max_tokens`` of
output) and settles to the real usage afterwards. Parallel sub-agents reserve under one lock, so together
they cannot start calls the budget could not pay for even if every one of them used its whole output limit.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from .config import price


class BudgetExceeded(Exception):
    """Raised instead of making a call that the remaining budget might not cover."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Any) -> Usage:
        def get(name: str) -> int:
            return int(getattr(usage, name, 0) or 0)

        return cls(
            input_tokens=get("input_tokens"),
            output_tokens=get("output_tokens"),
            cache_read_tokens=get("cache_read_input_tokens"),
            cache_write_tokens=get("cache_creation_input_tokens"),
        )

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total(self) -> int:
        return self.total_input + self.output_tokens


def cost_usd(model: str, usage: Usage) -> float:
    p = price(model)
    return (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_tokens * p.cache_read
        + usage.cache_write_tokens * p.cache_write
    ) / 1_000_000


def estimate_input_tokens(request: dict[str, Any]) -> int:
    """Conservative token estimate for a request (Turkish text runs at roughly 3 characters per token)."""
    parts = [request.get("system"), request.get("tools"), request.get("messages")]
    chars = len(json.dumps(parts, ensure_ascii=False))
    return chars // 3 + 1


@dataclass
class Reservation:
    usd: float
    tokens: int


class Budget:
    def __init__(
        self, usd_limit: float, token_limit: int, *, spent_usd: float = 0.0, spent_tokens: int = 0
    ) -> None:
        self.usd_limit = usd_limit
        self.token_limit = token_limit
        self.spent_usd = spent_usd
        self.spent_tokens = spent_tokens
        self.reserved_usd = 0.0
        self.reserved_tokens = 0
        self._lock = asyncio.Lock()

    @property
    def fraction_used(self) -> float:
        return max(self.spent_usd / self.usd_limit, self.spent_tokens / self.token_limit)

    def worst_case(self, model: str, input_tokens: int, max_tokens: int) -> Reservation:
        p = price(model)
        usd = (input_tokens * p.input + max_tokens * p.output) / 1_000_000
        return Reservation(usd=usd, tokens=input_tokens + max_tokens)

    async def reserve(
        self, model: str, input_tokens: int, max_tokens: int, *, keep_usd: float = 0.0
    ) -> Reservation:
        """Reserve a call's worst case, leaving ``keep_usd`` untouched (the lead's report reserve)."""
        need = self.worst_case(model, input_tokens, max_tokens)
        async with self._lock:
            usd_left = self.usd_limit - keep_usd - self.spent_usd - self.reserved_usd
            tokens_left = self.token_limit - self.spent_tokens - self.reserved_tokens
            if need.usd > usd_left:
                raise BudgetExceeded(
                    f"USD bütçesi: sonraki {model} çağrısı en fazla ${need.usd:.4f} tutabilir, "
                    f"${max(usd_left, 0):.4f} kaldı (bütçe ${self.usd_limit:.2f}"
                    + (f", rapor için ${keep_usd:.2f} ayrıldı)" if keep_usd else ")")
                )
            if need.tokens > tokens_left:
                raise BudgetExceeded(
                    f"token bütçesi: sonraki çağrı en fazla {need.tokens:,} token kullanabilir, "
                    f"{max(tokens_left, 0):,} kaldı (bütçe {self.token_limit:,})"
                )
            self.reserved_usd += need.usd
            self.reserved_tokens += need.tokens
        return need

    async def settle(self, reservation: Reservation, usd: float, tokens: int) -> None:
        async with self._lock:
            self.reserved_usd -= reservation.usd
            self.reserved_tokens -= reservation.tokens
            self.spent_usd += usd
            self.spent_tokens += tokens

    async def release(self, reservation: Reservation) -> None:
        await self.settle(reservation, 0.0, 0)
