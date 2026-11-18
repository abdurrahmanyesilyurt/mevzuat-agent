"""Budgets are enforced before every call; running out produces a partial report that says so."""

import asyncio

import pytest
from conftest import Q_REP_20_1, Q_RISK_10_1, finding

from mevzuat_agent.budget import Budget, BudgetExceeded, Usage, cost_usd
from mevzuat_agent.fakes import FakeRag, ScriptedClaude, reply, scripted_report, tool_use
from mevzuat_agent.orchestrator import Orchestrator

EXPENSIVE = 15_000  # output tokens per scripted worker turn: $0.15 each on claude-sonnet-5-5


def expensive_worker(obligation: str, article: str, paragraph: int, quote: str) -> list:
    return [
        reply(tool_use("get_article", {"doc_id": "6331", "article": article}), output_tokens=EXPENSIVE),
        reply(
            tool_use("record_finding", finding(obligation, "6331", article, paragraph, quote)),
            output_tokens=EXPENSIVE,
        ),
        reply(tool_use("finish", {"summary": "tamam"}), output_tokens=EXPENSIVE),
    ]


def workers():
    return {
        "T01": expensive_worker("Risk", "10", 1, Q_RISK_10_1),
        "T02": expensive_worker("Temsilci", "20", 1, Q_REP_20_1),
        "T03": expensive_worker("Risk tekrar", "10", 1, Q_RISK_10_1),
    }


def test_prices_per_million_tokens():
    assert cost_usd("claude-opus-5-5", Usage(1_000_000, 1_000_000)) == pytest.approx(24.0)
    assert cost_usd("claude-sonnet-5-5", Usage(1_000_000, 1_000_000)) == pytest.approx(12.0)
    assert cost_usd("claude-haiku-5-5", Usage(1_000_000, 1_000_000)) == pytest.approx(0.60)
    assert cost_usd("claude-sonnet-5-5", Usage(0, 0, cache_read_tokens=1_000_000)) == pytest.approx(0.10)


def test_parallel_reservations_cannot_overshoot():
    async def scenario():
        budget = Budget(1.0, 10**9)
        # each claude-sonnet-5-5 call may cost up to 10k input + 16k output tokens = $0.18
        return await asyncio.gather(
            *(budget.reserve("claude-sonnet-5-5", 10_000, 16_000) for _ in range(6)), return_exceptions=True
        )

    results = asyncio.run(scenario())
    # 5 x $0.18 fit in $1.00, the 6th does not
    assert sum(isinstance(r, BudgetExceeded) for r in results) == 1


def test_budget_exhaustion_gives_a_partial_report(make_pipeline):
    pipe = make_pipeline(["Risk", "Temsilci", "Risk 2"], workers(), budget_usd=1.40, max_parallel=1)
    result = pipe.run()

    statuses = {t.task_id: t.status for t in pipe.store.tasks("worker")}
    assert statuses["T01"] == "done"
    assert statuses["T03"] == "budget"
    assert result.status == "partial"
    assert result.report_md.startswith("> **Kısmi rapor.**")
    assert "USD bütçesi" in result.report_md and "bütçe bitti" in result.report_md
    # the lead still wrote the report from the reserve kept back for it
    assert pipe.store.task("report").status == "done" and "baş ajan" in result.report_md
    spent, _ = pipe.store.spend()
    assert spent <= 1.40


def test_without_a_reserve_the_report_falls_back_to_code(make_pipeline):
    pipe = make_pipeline(
        ["Risk", "Temsilci", "Risk 2"], workers(), budget_usd=0.70, report_reserve_usd=0.0, max_parallel=1
    )
    result = pipe.run()
    assert result.status == "partial"
    assert "rapor baş ajan tarafından yazılamadı" in result.report_md
    assert "## 6331 sayılı İş Sağlığı ve Güvenliği Kanunu" in result.report_md  # deterministic body
    assert "[6331 md. 10/1]" in result.report_md


def test_resume_with_a_larger_budget_finishes_the_run(make_pipeline, tmp_path):
    pipe = make_pipeline(["Risk", "Temsilci", "Risk 2"], workers(), budget_usd=1.40, max_parallel=1)
    assert pipe.run().status == "partial"
    stopped = [t.task_id for t in pipe.store.tasks("worker") if t.status == "budget"]
    assert stopped

    remaining = {tid: steps for tid, steps in pipe.worker.scripts.items() if steps}
    resumed = Orchestrator.load(
        tmp_path / "runs",
        "test-run",
        overrides={"budget_usd": 5.0},
        lead_client=ScriptedClaude({"report": [scripted_report]}),
        worker_client=ScriptedClaude(remaining),
        rag=FakeRag(),
    )
    result = asyncio.run(resumed.run())
    assert result.status == "completed"
    assert all(t.status == "done" for t in resumed.store.tasks("worker"))
    assert resumed.config.budget_usd == 5.0
