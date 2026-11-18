"""Loop engineering: parallel tools, stop reasons, limits, reminders, append-only history."""

import asyncio
from itertools import pairwise

from conftest import Q_BOARD_22_1, Q_RENEWAL_12_1, Q_RISK_10_1, finding, last_user_content, messages_of

from mevzuat_agent.fakes import FakeRag, refusal, reply, text, thinking, tool_use


def test_parallel_tool_calls_run_concurrently_and_return_in_one_message(make_pipeline):
    calls = [
        tool_use("search_mevzuat", {"query": "risk değerlendirmesi yenileme", "k": 3}),
        tool_use("get_article", {"doc_id": "6331", "article": "10"}),
        tool_use("get_article", {"doc_id": "16925", "article": "12"}),
    ]
    worker = [
        reply(thinking(), *calls),
        reply(tool_use("record_finding", finding("Yenileme", "16925", "12", 1, Q_RENEWAL_12_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker}, rag=FakeRag(delay=0.05))
    result = pipe.run()
    assert result.status == "completed"

    second = pipe.worker.requests_for("T01")[1]
    results = last_user_content(second)
    assert second.request["messages"][-1]["role"] == "user"
    assert [b["type"] for b in results] == ["tool_result"] * 3
    assert [b["tool_use_id"] for b in results] == [c.id for c in calls]
    assert not any(b.get("is_error") for b in results)
    assert "fıkra 1:" in results[1]["content"] and "doc_id=6331 article=10" in results[1]["content"]
    assert pipe.rag.max_in_flight == 3  # all three ran at the same time


def test_history_is_append_only_across_turns(make_pipeline):
    worker = [
        reply(thinking(), tool_use("get_article", {"doc_id": "6331", "article": "10"})),
        reply(
            text("Kaydediyorum."), tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))
        ),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    pipe.run()
    requests = [messages_of(r) for r in pipe.worker.requests_for("T01")]
    for earlier, later in pairwise(requests):
        assert later[: len(earlier)] == earlier
    stored = [m.api() for m in pipe.store.messages("T01")]
    assert stored[: len(requests[-1])] == requests[-1]


def test_failed_tool_returns_is_error_and_the_loop_continues(make_pipeline):
    worker = [
        reply(tool_use("get_article", {"doc_id": "6331", "article": "999"})),
        reply(tool_use("get_article", {"doc_id": "6331", "article": "10"})),
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    assert pipe.run().status == "completed"
    error = last_user_content(pipe.worker.requests_for("T01")[1])[0]
    assert error["is_error"] is True and "maddesi yok" in error["content"]


def test_max_tokens_cut_off_tool_call_is_not_run(make_pipeline):
    worker = [
        reply(tool_use("record_finding", {"obligation": "Ri"}), stop_reason="max_tokens"),
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    assert pipe.run().status == "completed"
    content = last_user_content(pipe.worker.requests_for("T01")[1])
    assert content[0]["type"] == "tool_result" and content[0]["is_error"] is True
    assert "kesildi" in content[0]["content"]
    assert content[1] == {
        "type": "text",
        "text": "Önceki yanıtın çıktı sınırında kesildi. Kaldığın yerden devam et ve daha kısa yaz.",
    }
    record_calls = [
        r for r in pipe.store.conn.execute("SELECT name FROM tool_calls WHERE name='record_finding'")
    ]
    assert len(record_calls) == 1  # only the complete call ran


def test_pause_turn_is_resent_unchanged(make_pipeline):
    paused = reply(thinking(), text("Devam ediyorum"), stop_reason="pause_turn")
    worker = [
        paused,
        *[
            reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
            reply(tool_use("finish", {"summary": "tamam"})),
        ],
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    assert pipe.run().status == "completed"
    first, second = (messages_of(r) for r in pipe.worker.requests_for("T01")[:2])
    assert second[:-1] == first and second[-1]["role"] == "assistant"  # no user message was added


def test_end_turn_without_finish_gets_one_nudge_then_ends(make_pipeline):
    worker = [
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(text("Bitti.")),
        reply(text("Gerçekten bitti.")),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    pipe.run()
    nudge = last_user_content(pipe.worker.requests_for("T01")[2])
    assert nudge == [
        {"type": "text", "text": "Bulguları record_finding ile kaydet; iş kalemi bittiyse finish çağır."}
    ]
    task = pipe.store.task("T01")
    assert (task.status, task.summary) == ("done", "Gerçekten bitti.")


def test_refusal_stops_the_task_with_its_reason(make_pipeline):
    pipe = make_pipeline(
        ["Risk", "Kurul"],
        {
            "T01": [refusal("cyber", "classifier")],
            "T02": [
                reply(tool_use("record_finding", finding("Kurul", "6331", "22", 1, Q_BOARD_22_1))),
                reply(tool_use("finish", {"summary": "tamam"})),
            ],
        },
    )
    result = pipe.run()
    task = pipe.store.task("T01")
    assert task.status == "refused" and "cyber" in task.reason and "classifier" in task.reason
    assert result.status == "partial" and "Kısmi rapor" in result.report_md
    assert pipe.store.task("T02").status == "done"  # the other sub-agent is unaffected


def test_finish_is_refused_after_a_rejected_finding_in_the_same_turn(make_pipeline):
    worker = [
        reply(
            tool_use("record_finding", finding("Risk", "6331", "10", 1, "uydurma bir alıntı metni burada")),
            tool_use("finish", {"summary": "erken"}),
        ),
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker})
    assert pipe.run().status == "completed"
    rejected, early_finish = last_user_content(pipe.worker.requests_for("T01")[1])
    assert (
        rejected["is_error"]
        and early_finish["is_error"]
        and "finish kabul edilmedi" in early_finish["content"]
    )
    assert pipe.store.task("T01").summary == "tamam"


def test_max_turns_stops_the_task_and_keeps_its_findings(make_pipeline):
    worker = [
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("search_mevzuat", {"query": "risk", "k": 2})),
        reply(tool_use("search_mevzuat", {"query": "kurul", "k": 2})),
    ]
    pipe = make_pipeline(
        ["Risk"], {"T01": worker}, worker={"model": "claude-sonnet-5-5", "effort": "medium", "max_turns": 3}
    )
    result = pipe.run()
    task = pipe.store.task("T01")
    assert task.status == "max_turns" and "3 model turu" in task.reason
    assert len(pipe.store.findings("T01")) == 1
    assert result.status == "partial"
    # with two turns left the next user message carries a reminder, after the tool results
    reminder = last_user_content(pipe.worker.requests_for("T01")[1])[-1]
    assert reminder["type"] == "text" and "2 model turun kaldı" in reminder["text"]


def test_same_call_three_times_is_no_progress(make_pipeline):
    same = {"query": "çalışan temsilcisi", "k": 5}
    worker = [reply(tool_use("search_mevzuat", same)) for _ in range(3)]
    pipe = make_pipeline(["Temsilci"], {"T01": worker})
    pipe.run()
    task = pipe.store.task("T01")
    assert task.status == "no_progress" and "3 kez" in task.reason
    assert len(pipe.rag.calls) == 2  # the third identical call was not executed
    final = pipe.store.messages("T01")[-1]
    assert final.role == "user" and final.content[0]["is_error"] is True  # history stays well-formed


def test_too_many_tool_calls_in_one_turn_are_not_run(make_pipeline):
    many = [tool_use("search_mevzuat", {"query": f"konu {i}", "k": 1}) for i in range(4)]
    worker = [
        reply(*many),
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Risk"], {"T01": worker}, max_tool_calls_per_turn=2)
    pipe.run()
    results = last_user_content(pipe.worker.requests_for("T01")[1])
    assert [bool(r.get("is_error")) for r in results] == [False, False, True, True]
    assert [c for c in pipe.rag.calls if c[0] == "search"] == [
        ("search", ("konu 0", 1)),
        ("search", ("konu 1", 1)),
    ]


def test_tool_results_are_truncated(make_pipeline):
    worker = [
        reply(tool_use("get_article", {"doc_id": "2872", "article": "11"})),
        reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
        reply(tool_use("finish", {"summary": "tamam"})),
    ]
    pipe = make_pipeline(["Atık"], {"T01": worker}, max_tool_result_chars=1000)
    pipe.run()
    content = last_user_content(pipe.worker.requests_for("T01")[1])[0]["content"]
    assert len(content) < 1200 and "karakter kısaltıldı" in content


def test_planner_validation_error_is_corrected(make_pipeline, tmp_path, profile):
    from mevzuat_agent.config import AgentConfig
    from mevzuat_agent.fakes import ScriptedClaude, scripted_report
    from mevzuat_agent.orchestrator import Orchestrator

    too_many = {"items": [{"title": f"Konu {i}", "focus": "kapsam"} for i in range(5)]}
    ok = {"items": [{"title": "Risk", "focus": "kapsam"}]}
    lead = ScriptedClaude(
        {
            "plan": [reply(tool_use("submit_plan", too_many)), reply(tool_use("submit_plan", ok))],
            "report": [scripted_report],
        }
    )
    worker = ScriptedClaude(
        {
            "T01": [
                reply(tool_use("record_finding", finding("Risk", "6331", "10", 1, Q_RISK_10_1))),
                reply(tool_use("finish", {"summary": "tamam"})),
            ]
        }
    )
    orch = Orchestrator.create(
        tmp_path,
        profile,
        AgentConfig(max_tasks=3),
        run_id="p",
        lead_client=lead,
        worker_client=worker,
        rag=FakeRag(),
    )
    result = asyncio.run(orch.run())
    assert result.status == "completed"
    error = last_user_content(lead.requests_for("plan")[1])[0]
    assert error["is_error"] and "en fazla 3" in error["content"]
    assert [t.task_id for t in orch.store.tasks("worker")] == ["T01"]
