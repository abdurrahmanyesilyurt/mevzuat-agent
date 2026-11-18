"""Every Claude call goes through here: request shape, budget reservation, retries, usage and tracing.

The client is injected. In production it is ``anthropic.AsyncAnthropic``; tests and ``mevzuat-agent demo``
pass a scripted fake with the same ``client.beta.messages.create(**request)`` coroutine.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic

from .budget import Budget, BudgetExceeded, Usage, cost_usd, estimate_input_tokens
from .config import FALLBACK_BETA, FALLBACK_MODELS, AgentConfig, RoleConfig
from .telemetry import tracer

log = logging.getLogger(__name__)

__all__ = ["BudgetExceeded", "ClaudeClient", "ModelCaller", "ModelUnavailable", "build_request", "dump_block"]


class ClaudeClient(Protocol):
    """Anything with ``.beta.messages.create(**kwargs)`` returning a message-like object."""

    beta: Any


class ModelUnavailable(Exception):
    """The call failed for good: a non-retryable API error, or retries ran out."""


def build_request(
    role: RoleConfig, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]
) -> dict[str, Any]:
    """The request body. No sampling parameters (temperature/top_p/top_k are rejected on these models),
    depth via ``output_config.effort``, ``tool_choice`` auto only (forced tool use is a 400 here)."""
    request: dict[str, Any] = {
        "model": role.model,
        "max_tokens": role.max_tokens,
        "system": system,
        "tools": tools,
        "tool_choice": {"type": "auto"},
        "messages": messages,
        "output_config": {"effort": role.effort},
        # The history is append-only, so each turn's prefix is the previous turn's request: cache it.
        "cache_control": {"type": "ephemeral"},
    }
    if role.model in FALLBACK_MODELS:
        # On a safety decline the API retries on a fallback model inside the same call.
        request["betas"] = [FALLBACK_BETA]
        request["fallbacks"] = "default"
    return request


def dump_block(block: Any) -> dict[str, Any]:
    """A response content block as the JSON that is stored and sent back on the next turn.

    ``by_alias=True`` matters: the fallback block's ``from`` field is ``from_`` in the SDK model, and a
    plain ``model_dump`` would send the wrong key back.
    """
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", exclude_none=True, by_alias=True)


@dataclass
class CallResult:
    response: Any
    content: list[dict[str, Any]]
    usage: Usage
    cost_usd: float
    duration_ms: int
    attempts: int


class ModelCaller:
    def __init__(
        self,
        client: ClaudeClient,
        budget: Budget,
        config: AgentConfig,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.client = client
        self.budget = budget
        self.config = config
        self.sleep = sleep
        self.rng = rng

    async def call(self, request: dict[str, Any], *, keep_usd: float = 0.0, task_id: str = "") -> CallResult:
        model = request["model"]
        reservation = await self.budget.reserve(
            model, estimate_input_tokens(request), request["max_tokens"], keep_usd=keep_usd
        )
        with tracer().start_as_current_span(f"chat {model}") as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": "anthropic",
                    "gen_ai.system": "anthropic",
                    "gen_ai.request.model": model,
                    "gen_ai.request.max_tokens": request["max_tokens"],
                    "mevzuat_agent.task_id": task_id,
                    "mevzuat_agent.effort": request.get("output_config", {}).get("effort", ""),
                }
            )
            started = time.perf_counter()
            try:
                response, attempts = await self._create_with_retries(request, span)
            except BaseException:
                await self.budget.release(reservation)
                raise
            duration_ms = int((time.perf_counter() - started) * 1000)
            usage = Usage.from_api(getattr(response, "usage", None))
            cost = cost_usd(model, usage)
            await self.budget.settle(reservation, cost, usage.total)
            span.set_attributes(
                {
                    "gen_ai.response.model": str(getattr(response, "model", model)),
                    "gen_ai.response.id": str(getattr(response, "id", "") or ""),
                    "gen_ai.response.finish_reasons": [str(getattr(response, "stop_reason", None))],
                    "gen_ai.usage.input_tokens": usage.total_input,
                    "gen_ai.usage.output_tokens": usage.output_tokens,
                    "gen_ai.usage.cache_read.input_tokens": usage.cache_read_tokens,
                    "gen_ai.usage.cache_creation.input_tokens": usage.cache_write_tokens,
                    "mevzuat_agent.cost_usd": round(cost, 6),
                    "mevzuat_agent.attempts": attempts,
                }
            )
        content = [dump_block(b) for b in response.content]
        return CallResult(response, content, usage, cost, duration_ms, attempts)

    async def _create_with_retries(self, request: dict[str, Any], span: Any) -> tuple[Any, int]:
        attempts = self.config.retry_attempts
        for attempt in range(1, attempts + 1):
            retry_after: float | None = None
            try:
                return await self.client.beta.messages.create(**request), attempt
            # Most specific first: spend caps are 429s that waiting does not fix.
            except (
                anthropic.EnforcedSpendLimitReachedError,
                anthropic.ContractSpendLimitReachedError,
            ) as exc:
                raise ModelUnavailable(f"harcama limitine ulaşıldı: {exc}") from exc
            except anthropic.RateLimitError as exc:
                error: Exception = exc
                retry_after = _retry_after(exc)
            except anthropic.OverloadedError as exc:  # 529
                error = exc
            except anthropic.InternalServerError as exc:  # 500, 503, 504
                error = exc
            except anthropic.APITimeoutError as exc:
                error = exc
            except anthropic.APIConnectionError as exc:
                error = exc
            except anthropic.APIStatusError as exc:
                if getattr(exc, "type", None) != "overloaded_error":
                    raise ModelUnavailable(f"Claude API hatası {exc.status_code}: {exc.message}") from exc
                error = exc

            if attempt == attempts:
                raise ModelUnavailable(f"{attempts} denemeden sonra vazgeçildi: {error}") from error
            delay = self._backoff(attempt, retry_after)
            span.add_event(
                "retry", {"attempt": attempt, "delay_s": round(delay, 3), "error": type(error).__name__}
            )
            log.warning(
                "model call failed, retrying",
                extra={"attempt": attempt, "delay_s": round(delay, 3), "error": type(error).__name__},
            )
            await self.sleep(delay)
        raise AssertionError("unreachable")

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        """Exponential backoff with equal jitter, capped; a server ``retry-after`` is a floor."""
        cap = min(self.config.retry_max_delay, self.config.retry_base_delay * 2 ** (attempt - 1))
        delay = cap / 2 + self.rng() * cap / 2
        if retry_after is not None:
            delay = max(delay, min(retry_after, self.config.retry_max_delay))
        return delay


def _retry_after(exc: anthropic.APIStatusError) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None
