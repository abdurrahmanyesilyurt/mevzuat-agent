from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mevzuat_agent.config import AgentConfig
from mevzuat_agent.fakes import FakeRag, ScriptedClaude, reply, scripted_report, thinking, tool_use
from mevzuat_agent.orchestrator import Orchestrator, RunResult
from mevzuat_agent.profile import CompanyProfile, load_profile

ROOT = Path(__file__).resolve().parents[1]

# Quotes copied verbatim from the fixture articles (mevzuat-rag /articles output).
Q_RISK_10_1 = (
    "İşveren, iş sağlığı ve güvenliği yönünden risk değerlendirmesi yapmak veya yaptırmakla yükümlüdür"
)
Q_RENEWAL_12_1 = (
    "çok tehlikeli, tehlikeli ve az tehlikeli işyerlerinde sırasıyla en geç iki, dört ve altı yılda bir"
)
Q_REP_20_1 = "Ellibir ile yüz arasında çalışanı bulunan işyerlerinde iki"
Q_BOARD_22_1 = "Elli ve daha fazla çalışanın bulunduğu ve altı aydan fazla süren sürekli işlerin yapıldığı"


@pytest.fixture
def profile() -> CompanyProfile:
    return load_profile(ROOT / "profiles" / "metal-atolyesi.json")


def finding(
    obligation: str, doc_id: str, article: str, paragraph: int, quote: str, status: str = "eksik"
) -> dict[str, Any]:
    return {
        "obligation": obligation,
        "applies": True,
        "reasoning": "Profil bilgisine göre.",
        "status": status,
        "action": "Gerekeni yap." if status != "uygun" else "—",
        "citations": [{"doc_id": doc_id, "article": article, "paragraph": paragraph, "quote": quote}],
    }


def plan(*titles: str):
    items = [{"title": t, "focus": f"{t} kapsamı"} for t in titles]
    return reply(thinking(), tool_use("submit_plan", {"items": items}))


def simple_worker(obligation: str = "Risk değerlendirmesi", quote: str = Q_RISK_10_1) -> list:
    """get_article → record_finding → finish (three turns)."""
    return [
        reply(thinking(), tool_use("get_article", {"doc_id": "6331", "article": "10"})),
        reply(tool_use("record_finding", finding(obligation, "6331", "10", 1, quote))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]


@dataclass
class Pipeline:
    lead: ScriptedClaude
    worker: ScriptedClaude
    rag: FakeRag
    orchestrator: Orchestrator
    sleeps: list[float]

    @property
    def store(self):
        return self.orchestrator.store

    def run(self) -> RunResult:
        return asyncio.run(self.orchestrator.run())


@pytest.fixture
def make_pipeline(tmp_path: Path, profile: CompanyProfile) -> Callable[..., Pipeline]:
    def make(
        titles: list[str],
        workers: dict[str, list],
        *,
        report: list | None = None,
        rag: FakeRag | None = None,
        worker_delay: float = 0.0,
        run_id: str = "test-run",
        **config: Any,
    ) -> Pipeline:
        lead = ScriptedClaude({"plan": [plan(*titles)], "report": report or [scripted_report]})
        worker = ScriptedClaude(workers, delay=worker_delay)
        rag = rag or FakeRag()
        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        orchestrator = Orchestrator.create(
            tmp_path / "runs",
            profile,
            AgentConfig(**config),
            run_id=run_id,
            lead_client=lead,
            worker_client=worker,
            rag=rag,
            sleep=fake_sleep,
            rng=lambda: 0.5,
        )
        return Pipeline(lead, worker, rag, orchestrator, sleeps)

    return make


def last_user_content(recorded) -> list[dict[str, Any]]:
    return recorded.request["messages"][-1]["content"]


def messages_of(recorded) -> list[dict[str, Any]]:
    return json.loads(recorded.messages_json)
