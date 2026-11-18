"""Crash in the middle of a run, then ``resume``: no duplicate findings, byte-identical replayed history."""

import asyncio
import json

import pytest
from conftest import Q_BOARD_22_1, Q_REP_20_1, Q_RISK_10_1, finding, messages_of, simple_worker

from mevzuat_agent.fakes import (
    FakeRag,
    ScriptedClaude,
    SimulatedCrash,
    reply,
    scripted_report,
    thinking,
    tool_use,
)
from mevzuat_agent.orchestrator import Orchestrator


def resume(tmp_path, workers, report=True):
    lead = ScriptedClaude({"report": [scripted_report] if report else []})
    worker = ScriptedClaude(workers)
    orch = Orchestrator.load(
        tmp_path / "runs", "test-run", lead_client=lead, worker_client=worker, rag=FakeRag()
    )
    return orch, lead, worker, asyncio.run(orch.run())


def stored_json(store, task_id):
    return json.dumps([m.api() for m in store.messages(task_id)], ensure_ascii=False)


def test_crash_at_a_model_call_then_resume(make_pipeline, tmp_path):
    t02 = [
        reply(thinking(), tool_use("get_article", {"doc_id": "6331", "article": "20"})),
        SimulatedCrash("process killed"),
    ]
    pipe = make_pipeline(["Risk", "Temsilci"], {"T01": simple_worker(), "T02": t02}, max_parallel=1)
    with pytest.raises(SimulatedCrash):
        pipe.run()
    crashed = pipe.worker.requests_for("T02")[-1]  # the request that was in flight when the process died
    assert pipe.store.task("T01").status == "done" and pipe.store.task("T02").status == "running"
    assert crashed.messages_json == stored_json(pipe.store, "T02")
    before = pipe.store.findings()
    pipe.store.close()

    orch, _, worker, result = resume(
        tmp_path,
        {
            "T02": [
                reply(tool_use("record_finding", finding("Temsilci", "6331", "20", 1, Q_REP_20_1))),
                reply(tool_use("finish", {"summary": "tamam"})),
            ]
        },
    )
    assert result.status == "completed"
    first_after = worker.requests_for("T02")[0]
    assert first_after.messages_json == crashed.messages_json  # byte-identical up to the crash point
    assert worker.requests_for("T01") == []  # finished tasks are not touched
    after = orch.store.findings()
    assert [f["tool_use_id"] for f in after][: len(before)] == [f["tool_use_id"] for f in before]
    assert len(after) == 2


def test_crash_during_tools_reruns_them_without_duplicates(make_pipeline, tmp_path):
    armed = {"on": True}

    async def kill_on_article_22(name, args):
        if armed["on"] and args == ("6331", "22"):
            await asyncio.sleep(0.01)  # let record_finding (cached article, no I/O) commit first
            raise SimulatedCrash("process killed during a tool call")

    record = tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))
    t01 = [
        reply(thinking(), tool_use("get_article", {"doc_id": "6331", "article": "10"})),
        reply(thinking(), record, tool_use("get_article", {"doc_id": "6331", "article": "22"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": t01}, rag=FakeRag(before=kill_on_article_22))
    with pytest.raises(SimulatedCrash):
        pipe.run()
    stored = pipe.store.messages("T01")
    assert stored[-1].role == "assistant" and stored[-1].stop_reason == "tool_use"  # results never saved
    assert len(pipe.store.findings("T01")) == 1  # but record_finding had already committed
    at_crash = stored_json(pipe.store, "T01")
    pipe.store.close()

    armed["on"] = False
    orch, _, worker, result = resume(
        tmp_path,
        {
            "T01": [
                reply(tool_use("record_finding", finding("Kurul", "6331", "22", 1, Q_BOARD_22_1))),
                reply(tool_use("finish", {"summary": "tamam"})),
            ]
        },
    )
    assert result.status == "completed"

    findings = orch.store.findings("T01")
    assert [f["obligation"] for f in findings] == ["Risk", "Kurul"]  # the replayed record_finding was a no-op
    first_after = messages_of(worker.requests_for("T01")[0])
    assert json.dumps(first_after[: len(json.loads(at_crash))], ensure_ascii=False) == at_crash
    results = first_after[-1]["content"]
    assert [r["tool_use_id"] for r in results] == [record.id, first_after[-2]["content"][-1]["id"]]
    assert not any(r.get("is_error") for r in results)
    assert sum(1 for m in orch.store.messages("T01") if m.role == "assistant") == 4
    assert orch.store.count_events("resume_turn") == 1


def test_resume_of_a_finished_run_changes_nothing(make_pipeline, tmp_path):
    pipe = make_pipeline(["Risk"], {"T01": simple_worker()})
    first = pipe.run()
    pipe.store.close()
    _, lead, worker, result = resume(tmp_path, {}, report=False)
    assert result.status == first.status == "completed"
    assert lead.requests == [] and worker.requests == []
    assert result.report_md.split("## Görev durumu")[0] == first.report_md.split("## Görev durumu")[0]


def test_messages_table_is_append_only(make_pipeline):
    import sqlite3

    pipe = make_pipeline(["Risk"], {"T01": simple_worker()})
    pipe.run()
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        pipe.store.conn.execute("UPDATE messages SET content_json = '[]' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        pipe.store.conn.execute("DELETE FROM messages")
    assert pipe.store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
