"""The agent loop, owned by this repo: one instance per task (planner, each sub-agent, reporter).

Rules it keeps:

- **Append-only history.** ``response.content`` is stored and replayed as returned (thinking and fallback
  blocks included); earlier messages are never edited or deleted. Per-turn reminders go into the *next* user
  message as an extra text block after the tool results.
- **Parallel tools, one reply.** All ``tool_use`` blocks of a turn run concurrently and every result goes
  back in a single user message; failures are ``is_error: true`` results, not exceptions.
- **Every stop reason is handled.** ``tool_use``, ``end_turn``/``stop_sequence`` (nudge once, then stop),
  ``max_tokens`` (tools of a cut-off turn are not run; ask to continue), ``pause_turn`` (resend unchanged),
  ``refusal`` (stop the task with the reason), ``model_context_window_exceeded`` and anything unknown (stop).
- **Limits.** Max turns per task, the run budget (checked before each call), and no-progress detection
  (the same tool with the same input ``no_progress_repeats`` times stops the task).
- **Durable.** Each assistant turn and each tool round is committed before the next step, so ``resume``
  rebuilds the loop state from the database alone.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from opentelemetry.trace import Status, StatusCode

from .budget import Budget, BudgetExceeded
from .config import AgentConfig, RoleConfig
from .llm import ModelCaller, ModelUnavailable, build_request
from .prompts import turn_reminder
from .store import Store
from .telemetry import tracer
from .tools import TERMINAL, Toolbox, ToolContext, ToolOutcome

log = logging.getLogger(__name__)

NUDGE = {
    "planner": "Planı düz metin olarak değil, submit_plan aracıyla gönder.",
    "worker": "Bulguları record_finding ile kaydet; iş kalemi bittiyse finish çağır.",
    "reporter": "Raporu düz metin olarak değil, submit_report aracıyla gönder.",
}
CUT_OFF = "Önceki yanıtın çıktı sınırında kesildi. Kaldığın yerden devam et ve daha kısa yaz."
TOOL_CUT_OFF = (
    "Çalıştırılmadı: yanıt çıktı sınırında kesildi, bu çağrının girdisi eksik olabilir. "
    "Daha kısa bir girdiyle yeniden çağır."
)
MAX_PAUSES = 3
MAX_CUT_OFFS = 3


@dataclass
class Outcome:
    status: str  # done | max_turns | no_progress | budget | refused | failed
    reason: str | None = None
    data: Any = None


def tool_result(tool_use_id: str, text: str, is_error: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id, "content": text}
    if is_error:
        block["is_error"] = True
    return block


def text_of(content: list[dict[str, Any]]) -> str:
    """Text blocks only; thinking, fallback and tool blocks carry no answer text."""
    return "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()


def _trailing(values: list[str | None], value: str) -> int:
    n = 0
    for v in reversed(values):
        if v != value:
            break
        n += 1
    return n


def _call_key(block: dict[str, Any]) -> str:
    return block["name"] + ":" + json.dumps(block.get("input") or {}, sort_keys=True, ensure_ascii=False)


class AgentLoop:
    def __init__(
        self,
        *,
        task_id: str,
        role: str,
        system: str,
        toolbox: Toolbox,
        caller: ModelCaller,
        store: Store,
        budget: Budget,
        config: AgentConfig,
        keep_usd: float = 0.0,
    ) -> None:
        self.task_id = task_id
        self.role = role
        self.role_cfg: RoleConfig = config.role(role)
        self.system = system
        self.toolbox = toolbox
        self.caller = caller
        self.store = store
        self.budget = budget
        self.config = config
        self.keep_usd = keep_usd

        stored = store.messages(task_id)
        self.messages: list[dict[str, Any]] = [m.api() for m in stored]
        self.stop_reasons: list[str | None] = [m.stop_reason for m in stored if m.role == "assistant"]
        self.turns = len(self.stop_reasons)
        # Rebuild the no-progress counters from every assistant turn that was already handled.
        handled = stored[:-1] if stored and stored[-1].role == "assistant" else stored
        self.repeats: Counter[str] = Counter(
            _call_key(b)
            for m in handled
            if m.role == "assistant"
            for b in m.content
            if b.get("type") == "tool_use"
        )

    async def run(self) -> Outcome:
        if not self.messages:
            raise ValueError(f"task {self.task_id} has no first message")
        if self.messages[-1]["role"] == "assistant":
            # Resumed after a crash: the turn was saved, what followed it was not. Tool calls are re-run
            # (reads are idempotent, record_finding is deduplicated by tool_use_id).
            self.store.event("resume_turn", self.task_id, turn=self.turns, stop_reason=self.stop_reasons[-1])
            outcome = await self._handle(self.messages[-1]["content"], self.stop_reasons[-1], None)
            if outcome:
                return outcome

        while True:
            if self.turns >= self.role_cfg.max_turns:
                return self._end(
                    Outcome("max_turns", f"{self.role_cfg.max_turns} model turu sınırına ulaşıldı")
                )
            request = build_request(self.role_cfg, self.system, self.toolbox.definitions, self.messages)
            try:
                result = await self.caller.call(request, keep_usd=self.keep_usd, task_id=self.task_id)
            except BudgetExceeded as exc:
                self.store.event("budget_stop", self.task_id, reason=str(exc))
                return self._end(Outcome("budget", str(exc)))
            except ModelUnavailable as exc:
                return self._end(Outcome("failed", str(exc)))

            stop_reason = getattr(result.response, "stop_reason", None)
            self.turns += 1
            self.store.commit_assistant_turn(
                self.task_id,
                result.content,
                {
                    "turn": self.turns,
                    "model": request["model"],
                    "response_model": str(getattr(result.response, "model", "") or ""),
                    "stop_reason": stop_reason,
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                    "cache_read_tokens": result.usage.cache_read_tokens,
                    "cache_write_tokens": result.usage.cache_write_tokens,
                    "cost_usd": result.cost_usd,
                    "attempts": result.attempts,
                    "duration_ms": result.duration_ms,
                },
            )
            self.messages.append({"role": "assistant", "content": result.content})
            self.stop_reasons.append(stop_reason)
            log.info(
                "model turn",
                extra={
                    "task_id": self.task_id,
                    "turn": self.turns,
                    "stop_reason": stop_reason,
                    "input_tokens": result.usage.total_input,
                    "output_tokens": result.usage.output_tokens,
                    "cost_usd": round(result.cost_usd, 6),
                },
            )
            outcome = await self._handle(
                result.content, stop_reason, getattr(result.response, "stop_details", None)
            )
            if outcome:
                return outcome

    # stop reasons -------------------------------------------------------------------------------------
    async def _handle(
        self, content: list[dict[str, Any]], stop_reason: str | None, details: Any
    ) -> Outcome | None:
        tool_uses = [b for b in content if b.get("type") == "tool_use"]

        if tool_uses and stop_reason in ("tool_use", "end_turn", "stop_sequence"):
            # every tool_use needs its tool_result before the next request, whatever the stop reason says
            return await self._tool_round(tool_uses)

        if stop_reason == "pause_turn":
            # The server paused a long turn; sending the history back unchanged lets it continue.
            if _trailing(self.stop_reasons, "pause_turn") > MAX_PAUSES:
                return self._end(Outcome("failed", f"{MAX_PAUSES} kez üst üste pause_turn"))
            return None

        if stop_reason == "max_tokens":
            if _trailing(self.stop_reasons, "max_tokens") >= MAX_CUT_OFFS:
                cut = [tool_result(b["id"], TOOL_CUT_OFF, True) for b in tool_uses] or None
                return self._end(
                    Outcome("failed", f"{MAX_CUT_OFFS} yanıt üst üste çıktı sınırında kesildi"), cut
                )
            # A tool call cut off mid-input may parse as a valid but truncated object: never run it.
            reply = [tool_result(b["id"], TOOL_CUT_OFF, True) for b in tool_uses]
            reply.append({"type": "text", "text": CUT_OFF})
            self._append_user(reply)
            return None

        if stop_reason == "refusal":
            # Never run tools from a refused turn; the server-side fallback already had its chance.
            category = getattr(details, "category", None)
            explanation = getattr(details, "explanation", None)
            reason = "model isteği reddetti" + (f" (kategori: {category})" if category else "")
            if explanation:
                reason += f": {explanation}"
            cut = [tool_result(b["id"], "Çalıştırılmadı: tur reddedildi.", True) for b in tool_uses] or None
            return self._end(Outcome("refused", reason), cut)

        if stop_reason in ("end_turn", "stop_sequence") or stop_reason == "tool_use":
            if _trailing(self.stop_reasons, stop_reason) >= 2:
                if self.role == "worker" and self.store.findings(self.task_id):
                    return self._end(Outcome("done", "finish çağrılmadan bitti", data=text_of(content)))
                return self._end(
                    Outcome("failed", f"{'/'.join(sorted(TERMINAL & self.toolbox.names))} çağrılmadı")
                )
            self._append_user([{"type": "text", "text": NUDGE[self.role]}])
            return None

        if stop_reason == "model_context_window_exceeded":
            return self._end(Outcome("failed", "bağlam penceresi doldu"))
        return self._end(Outcome("failed", f"beklenmeyen stop_reason: {stop_reason}"))

    # tools --------------------------------------------------------------------------------------------
    async def _tool_round(self, tool_uses: list[dict[str, Any]]) -> Outcome | None:
        limit = self.config.max_tool_calls_per_turn
        runnable, skipped = tool_uses[:limit], tool_uses[limit:]

        for block in runnable:
            key = _call_key(block)
            self.repeats[key] += 1
            if self.repeats[key] >= self.config.no_progress_repeats:
                reason = f"ilerleme yok: {block['name']} aynı girdiyle {self.repeats[key]} kez çağrıldı"
                self.store.event("no_progress", self.task_id, tool=block["name"], input=block.get("input"))
                stopped = [
                    tool_result(b["id"], "Çalıştırılmadı: görev durduruldu (ilerleme yok).", True)
                    for b in tool_uses
                ]
                return self._end(Outcome("no_progress", reason), stopped)

        ctx = ToolContext()
        regular = [b for b in runnable if b["name"] not in TERMINAL]
        terminal = [b for b in runnable if b["name"] in TERMINAL]
        outcomes: dict[str, ToolOutcome] = dict(
            zip(
                [b["id"] for b in regular],
                await asyncio.gather(*(self._run_tool(b, ctx) for b in regular)),
                strict=True,
            )
        )
        for block in terminal:  # after the others, so finish can see a rejected finding in the same turn
            outcomes[block["id"]] = await self._run_tool(block, ctx)

        results = []
        skipped_ids = {b["id"] for b in skipped}
        for block in tool_uses:
            if block["id"] in skipped_ids:
                results.append(
                    tool_result(
                        block["id"], f"Çalıştırılmadı: bir turda en fazla {limit} araç çağrısı.", True
                    )
                )
            else:
                o = outcomes[block["id"]]
                results.append(tool_result(block["id"], o.content, o.is_error))

        accepted = next((outcomes[b["id"]] for b in terminal if outcomes[b["id"]].terminal), None)
        if accepted is not None:
            return self._end(Outcome("done", data=accepted.data), results)

        reminder = turn_reminder(self.role, self.role_cfg.max_turns - self.turns, self.budget.fraction_used)
        if reminder:
            results.append({"type": "text", "text": reminder})
        self._append_user(results)
        return None

    async def _run_tool(self, block: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
        name = block["name"]
        with tracer().start_as_current_span(f"execute_tool {name}") as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": name,
                    "gen_ai.tool.call.id": block["id"],
                    "mevzuat_agent.task_id": self.task_id,
                }
            )
            started = time.perf_counter()
            try:
                outcome = await self.toolbox.execute(block, ctx)
            except Exception as exc:  # a bug in a tool must not kill the task; the model sees an error
                log.exception("tool crashed", extra={"task_id": self.task_id, "tool": name})
                outcome = ToolOutcome(
                    f"Araç hatası ({type(exc).__name__}). Başka bir yol dene.", is_error=True
                )
            duration_ms = int((time.perf_counter() - started) * 1000)
            span.set_attribute("mevzuat_agent.is_error", outcome.is_error)
            span.set_attribute("mevzuat_agent.verifier_rejected", outcome.rejected)
            if outcome.is_error:
                span.set_status(Status(StatusCode.ERROR, outcome.content[:200]))
        self.store.record_tool_call(
            self.task_id,
            block["id"],
            name,
            block.get("input"),
            outcome.content,
            is_error=outcome.is_error,
            rejected=outcome.rejected,
            duration_ms=duration_ms,
        )
        if outcome.rejected:
            self.store.event(
                "verifier_rejection", self.task_id, tool_use_id=block["id"], message=outcome.content
            )
            log.info(
                "verifier rejected a finding", extra={"task_id": self.task_id, "tool_use_id": block["id"]}
            )
        return outcome

    # persistence --------------------------------------------------------------------------------------
    def _append_user(self, content: list[dict[str, Any]]) -> None:
        self.store.close_turn(self.task_id, content)
        self.messages.append({"role": "user", "content": content})

    def _end(self, outcome: Outcome, content: list[dict[str, Any]] | None = None) -> Outcome:
        summary = None if outcome.data is None else str(outcome.data)
        self.store.close_turn(
            self.task_id, content, status=outcome.status, reason=outcome.reason, summary=summary
        )
        if content is not None:
            self.messages.append({"role": "user", "content": content})
        self.store.event(
            "task_end", self.task_id, status=outcome.status, reason=outcome.reason, turns=self.turns
        )
        log.info(
            "task ended",
            extra={
                "task_id": self.task_id,
                "status": outcome.status,
                "reason": outcome.reason,
                "turns": self.turns,
            },
        )
        return outcome
