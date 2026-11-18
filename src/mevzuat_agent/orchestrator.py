"""Run orchestration: plan → parallel sub-agents (bounded by a semaphore) → report, resumable at any point."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import random
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .budget import Budget
from .config import AgentConfig
from .llm import ClaudeClient, ModelCaller
from .loop import AgentLoop, Outcome
from .profile import CompanyProfile
from .prompts import (
    PLANNER_SYSTEM,
    REPORTER_SYSTEM,
    WORKER_SYSTEM,
    planner_message,
    reporter_message,
    worker_message,
)
from .rag import CachedRag, RagClient
from .report import compose, render_findings
from .store import UNFINISHED, Store, Task
from .telemetry import tracer
from .tools import Toolbox
from .verifier import CitationVerifier

log = logging.getLogger(__name__)

SYSTEMS = {"planner": PLANNER_SYSTEM, "worker": WORKER_SYSTEM, "reporter": REPORTER_SYSTEM}


def new_run_id() -> str:
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | partial | failed
    report_md: str
    report_path: Path
    partial_reasons: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(
        self,
        store: Store,
        profile: CompanyProfile,
        config: AgentConfig,
        *,
        lead_client: ClaudeClient,
        worker_client: ClaudeClient,
        rag: RagClient,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.store = store
        self.profile = profile
        self.config = config
        spent_usd, spent_tokens = store.spend()
        self.budget = Budget(
            config.budget_usd, config.budget_tokens, spent_usd=spent_usd, spent_tokens=spent_tokens
        )
        self.rag = CachedRag(rag)
        self.verifier = CitationVerifier(self.rag, min_quote_chars=config.min_quote_chars)
        self.lead = ModelCaller(lead_client, self.budget, config, sleep=sleep, rng=rng)
        self.worker = ModelCaller(worker_client, self.budget, config, sleep=sleep, rng=rng)
        self.active_workers = 0
        self.max_active_workers = 0

    # construction -------------------------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        runs_dir: str | Path,
        profile: CompanyProfile,
        config: AgentConfig,
        *,
        run_id: str | None = None,
        **kw: Any,
    ) -> Orchestrator:
        store = Store.open(runs_dir, run_id or new_run_id(), create=True)
        store.create_run(profile.model_dump_json(), config.model_dump_json())
        store.add_task("plan", "planner", 0, "Denetim planı")
        store.append_user("plan", planner_message(profile, config.max_tasks))
        store.event("run_created", profile=profile.name)
        return cls(store, profile, config, **kw)

    @classmethod
    def load(
        cls, runs_dir: str | Path, run_id: str, *, overrides: dict[str, Any] | None = None, **kw: Any
    ) -> Orchestrator:
        store = Store.open(runs_dir, run_id)
        row = store.run()
        config = AgentConfig.model_validate_json(row["config_json"])
        if overrides := {k: v for k, v in (overrides or {}).items() if v is not None}:
            config = config.model_copy(update=overrides)
            store.update_run(config_json=config.model_dump_json())
        profile = CompanyProfile.model_validate_json(row["profile_json"])
        return cls(store, profile, config, **kw)

    # the run ------------------------------------------------------------------------------------------
    async def run(self) -> RunResult:
        resumed = self.store.count_events("run_started", "run_resumed") > 0
        with tracer().start_as_current_span("agent.run") as span:
            span.set_attributes(
                {
                    "mevzuat_agent.run_id": self.store.run_id,
                    "mevzuat_agent.profile": self.profile.name,
                    "mevzuat_agent.resumed": resumed,
                    "mevzuat_agent.budget_usd": self.config.budget_usd,
                    "mevzuat_agent.max_parallel": self.config.max_parallel,
                }
            )
            self.store.update_run(status="running")
            self.store.event("run_resumed" if resumed else "run_started")
            log.info("run started", extra={"run_id": self.store.run_id, "resumed": resumed})

            plan = self.store.task("plan")
            assert plan is not None
            if plan.status != "done":
                outcome = await self._run_task(plan, keep_usd=self.config.report_reserve_usd)
                if outcome.status != "done":
                    return self._finish(
                        "failed",
                        f"plan yapılamadı: {outcome.reason}",
                        body=None,
                        partial=[f"plan yapılamadı ({outcome.reason})"],
                    )

            pending = [t for t in self.store.tasks("worker") if t.status in UNFINISHED]
            semaphore = asyncio.Semaphore(self.config.max_parallel)
            await asyncio.gather(*(self._run_worker(t, semaphore) for t in pending))

            partial = [
                f"{t.task_id} {t.title}: {t.reason or t.status}"
                for t in self.store.tasks("worker")
                if t.status != "done"
            ]
            body, written_by, report_problem = await self._report(workers_ran=bool(pending))
            if report_problem:
                partial.append(report_problem)
            status = "partial" if partial else "completed"
            span.set_attribute("mevzuat_agent.status", status)
            return self._finish(status, None, body=body, partial=partial, written_by=written_by)

    async def _run_worker(self, task: Task, semaphore: asyncio.Semaphore) -> None:
        async with semaphore:
            self.active_workers += 1
            self.max_active_workers = max(self.max_active_workers, self.active_workers)
            try:
                if not self.store.messages(task.task_id):
                    self.store.append_user(
                        task.task_id, worker_message(task.task_id, task.title, task.focus, self.profile)
                    )
                await self._run_task(task, keep_usd=self.config.report_reserve_usd)
            finally:
                self.active_workers -= 1

    async def _run_task(
        self,
        task: Task,
        *,
        keep_usd: float,
        allowed_markers: set[str] | None = None,
        required_markers: list[tuple[str, list[str]]] | None = None,
    ) -> Outcome:
        toolbox = Toolbox(
            role=task.role,
            task_id=task.task_id,
            store=self.store,
            rag=self.rag,
            verifier=self.verifier,
            config=self.config,
            allowed_markers=allowed_markers,
            required_markers=required_markers,
        )
        loop = AgentLoop(
            task_id=task.task_id,
            role=task.role,
            system=SYSTEMS[task.role],
            toolbox=toolbox,
            caller=self.lead if task.role in ("planner", "reporter") else self.worker,
            store=self.store,
            budget=self.budget,
            config=self.config,
            keep_usd=keep_usd,
        )
        with tracer().start_as_current_span("agent.task") as span:
            span.set_attributes(
                {
                    "mevzuat_agent.task_id": task.task_id,
                    "mevzuat_agent.role": task.role,
                    "mevzuat_agent.title": task.title,
                    "gen_ai.agent.name": f"{task.role}:{task.task_id}",
                }
            )
            self.store.update_task(task.task_id, status="running")
            try:
                outcome = await loop.run()
            except Exception as exc:  # unexpected bug: fail this task, keep the others running
                log.exception("task crashed", extra={"task_id": task.task_id})
                outcome = Outcome("failed", f"beklenmeyen hata: {type(exc).__name__}: {exc}")
                self.store.update_task(task.task_id, status="failed", reason=outcome.reason)
            span.set_attribute("mevzuat_agent.status", outcome.status)
            if outcome.reason:
                span.set_attribute("mevzuat_agent.reason", outcome.reason)
        return outcome

    async def _report(self, *, workers_ran: bool) -> tuple[str, str, str | None]:
        """Returns (body, written_by, problem). The lead writes the body when it can."""
        findings = self.store.findings()
        if not findings:
            return render_findings(self.profile, findings), "otomatik (bulgu yok)", None

        reporters = self.store.tasks("reporter")
        last = reporters[-1] if reporters else None
        if last and last.status == "done" and not workers_ran:
            return last.summary or "", "baş ajan", None
        if last and not workers_ran and last.status not in UNFINISHED:
            # The lead refused, looped or ran out of turns on these findings: do not try again.
            return render_findings(self.profile, findings), "otomatik", f"rapor yazılamadı ({last.reason})"

        if last is None or workers_ran or last.status == "done":
            task_id = "report" if last is None else f"report-{len(reporters) + 1}"
            incomplete = [
                {"iş_kalemi": t.title, "durum": t.status, "neden": t.reason or ""}
                for t in self.store.tasks("worker")
                if t.status != "done"
            ]
            self.store.add_task(task_id, "reporter", 1000 + len(reporters), "Denetim raporu")
            self.store.append_user(task_id, reporter_message(self.profile, findings, incomplete))
            last = self.store.task(task_id)
            assert last is not None

        allowed = {c["marker"] for f in findings for c in f["citations"]}
        required = [
            (f["obligation"], [c["marker"] for c in f["citations"]])
            for f in findings
            if f["applies"] and f["status"] == "eksik"
        ]
        outcome = await self._run_task(last, keep_usd=0.0, allowed_markers=allowed, required_markers=required)
        if outcome.status == "done" and outcome.data:
            return str(outcome.data), "baş ajan", None
        return (
            render_findings(self.profile, findings),
            "otomatik",
            f"rapor baş ajan tarafından yazılamadı ({outcome.reason})",
        )

    def _finish(
        self,
        status: str,
        note: str | None,
        *,
        body: str | None,
        partial: list[str],
        written_by: str = "otomatik",
    ) -> RunResult:
        body = body if body is not None else render_findings(self.profile, self.store.findings())
        report_md = compose(self.store, self.profile, body, written_by=written_by, partial_reasons=partial)
        report_path = self.store.path.with_suffix(".md")
        report_path.write_text(report_md, encoding="utf-8")
        self.store.update_run(status=status, note=note or "; ".join(partial) or None, report_md=report_md)
        self.store.event("run_finished", status=status, partial=partial)
        log.info("run finished", extra={"run_id": self.store.run_id, "status": status, "partial": partial})
        return RunResult(self.store.run_id, status, report_md, report_path, partial)
