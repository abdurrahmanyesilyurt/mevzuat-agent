"""Plan → parallel sub-agents → verified findings → report, with the scripted demo scenario."""

import asyncio

from conftest import Q_REP_20_1, finding, last_user_content, simple_worker

from mevzuat_agent.config import AgentConfig
from mevzuat_agent.fakes import (
    RISK_RENEWAL_FABRICATED,
    FakeRag,
    ScriptedClaude,
    demo_scripts,
    reply,
    tool_use,
)
from mevzuat_agent.orchestrator import Orchestrator


def run_demo(tmp_path, profile, **config):
    lead_scripts, worker_scripts = demo_scripts()
    lead, worker = ScriptedClaude(lead_scripts), ScriptedClaude(worker_scripts, delay=0.01)
    orch = Orchestrator.create(
        tmp_path,
        profile,
        AgentConfig(**config),
        run_id="demo",
        lead_client=lead,
        worker_client=worker,
        rag=FakeRag(delay=0.01),
    )
    return orch, lead, worker, asyncio.run(orch.run())


def test_end_to_end(tmp_path, profile):
    orch, lead, worker, result = run_demo(tmp_path, profile)
    store = orch.store
    assert result.status == "completed" and not result.partial_reasons
    assert lead.remaining() == {} and worker.remaining() == {}

    assert [(t.task_id, t.status) for t in store.tasks()] == [
        ("plan", "done"),
        ("T01", "done"),
        ("T02", "done"),
        ("T03", "done"),
        ("report", "done"),
    ]
    findings = store.findings()
    assert [f["obligation"] for f in findings] == [
        "Risk değerlendirmesinin yenilenmesi",
        "Risk değerlendirmesi yapma yükümlülüğü",
        "Çalışan temsilcisi görevlendirme",
        "Çalışanlara aydınlatma",
        "Veri Sorumluları Siciline (VERBİS) kayıt",
    ]
    assert all(c["marker"] for f in findings for c in f["citations"])

    # the verifier rejected the fabricated quote once and accepted the corrected one
    t01 = worker.requests_for("T01")
    rejection = last_user_content(t01[2])[0]
    assert rejection["is_error"] is True and "alıntı bu fıkrada geçmiyor" in rejection["content"]
    stats = store.task_stats()
    assert stats["T01"]["rejected"] == 1 and stats["T01"]["record_calls"] == 3
    assert RISK_RENEWAL_FABRICATED not in result.report_md

    # the report: lead body, every marker verified, gaps listed, code-generated status table and appendix
    report = result.report_md
    assert "Rapor gövdesi: baş ajan" in report
    for marker in ("[16925 md. 12/1]", "[6331 md. 20/1]", "[6698 md. 10/1]", "[6698 md. 16/2]"):
        assert marker in report
    assert report.index("Eksik: Çalışan temsilcisi") < report.index("Uygun: Risk değerlendirmesi yapma")
    assert "## Görev durumu" in report and "## Ek: doğrulanmış alıntılar" in report
    assert result.report_path.read_text(encoding="utf-8") == report
    assert store.run()["status"] == "completed"


def test_sub_agents_run_in_parallel(tmp_path, profile):
    orch, _, worker, _ = run_demo(tmp_path, profile)
    assert orch.max_active_workers == 3 and worker.max_in_flight == 3


def test_concurrency_never_exceeds_max_parallel(make_pipeline):
    titles = [f"Konu {i}" for i in range(1, 7)]
    workers = {f"T{i:02d}": simple_worker() for i in range(1, 7)}
    pipe = make_pipeline(titles, workers, worker_delay=0.02, max_parallel=2)
    assert pipe.run().status == "completed"
    assert pipe.orchestrator.max_active_workers == 2
    assert pipe.worker.max_in_flight == 2  # parallel, but never more than --max-parallel


def test_report_guardrail_rejects_unverified_citations_and_dropped_gaps(make_pipeline):
    bad = (
        "# Rapor\n\nRisk değerlendirmesi eksik [6331 md. 10/1]. Ayrıca [6331 md. 99/1] uygulanır.\n"
        + "x" * 50
    )
    dropped = "# Rapor\n\nHer şey yolunda, eksik yok. Bu rapor yeterince uzun olsun diye biraz daha metin.\n"
    good = "# Rapor\n\n## 6331\n\n- Eksik: Risk değerlendirmesi [6331 md. 10/1]. Yapılacak: yenile.\n"
    pipe = make_pipeline(
        ["Risk"],
        {"T01": simple_worker()},
        report=[reply(tool_use("submit_report", {"markdown": m})) for m in (bad, dropped, good)],
    )
    result = pipe.run()
    assert result.status == "completed" and "Yapılacak: yenile." in result.report_md
    errors = [last_user_content(r)[0]["content"] for r in pipe.lead.requests_for("report")[1:]]
    assert "[6331 md. 99/1]" in errors[0]
    assert "eksik bulgu raporda yok: Risk değerlendirmesi" in errors[1]


def test_planned_tasks_get_the_profile_and_their_work_item(make_pipeline):
    pipe = make_pipeline(
        ["Çalışan temsilcisi"],
        {
            "T01": [
                reply(tool_use("record_finding", finding("Temsilci", "6331", "20", 1, Q_REP_20_1))),
                reply(tool_use("finish", {"summary": "tamam"})),
            ]
        },
    )
    pipe.run()
    first = pipe.worker.requests_for("T01")[0].request
    body = first["messages"][0]["content"]
    assert '<work_item id="T01">' in body and "Başlık: Çalışan temsilcisi" in body
    assert '"employees": 60' in body and "veridir" in first["system"]
