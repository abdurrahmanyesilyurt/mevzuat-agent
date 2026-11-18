"""Eval scoring, the dry run and the command line (offline paths only)."""

import json

from conftest import ROOT

from mevzuat_agent.cli import main
from mevzuat_agent.config import AgentConfig
from mevzuat_agent.eval import dry_run, load_expected, load_profiles, markdown_table, score
from mevzuat_agent.store import Store


def test_dry_run_prints_bounds_and_caps():
    expected = load_expected(ROOT / "eval" / "expected.json")
    out = dry_run(load_profiles(ROOT / "profiles", expected), expected, AgentConfig())
    assert "no API calls" in out
    for name in expected["profiles"]:
        assert name in out
    assert "≤12×12 = 144" in out and "$5.00 |" in out
    assert "Maximum cost for all 3 profiles: $15.00" in out


def test_cli_demo_status_report_and_dry_run(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    monkeypatch.chdir(ROOT)
    runs = tmp_path / "runs"
    assert main(["--log-level", "WARNING", "demo", "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "[16925 md. 12/1]" in out
    run_id = next(runs.glob("*.db")).stem

    assert main(["status", run_id, "--runs-dir", str(runs), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["status"] == "completed"
    assert [t["task_id"] for t in status["tasks"]] == ["plan", "T01", "T02", "T03", "report"]
    assert status["tasks"][1]["rejected"] == 1

    assert main(["status", run_id, "--runs-dir", str(runs)]) == 0
    assert "tamamlandı" in capsys.readouterr().out

    assert main(["report", run_id, "--runs-dir", str(runs)]) == 0
    assert capsys.readouterr().out.strip() == (runs / f"{run_id}.md").read_text(encoding="utf-8").strip()

    assert main(["eval", "--dry-run"]) == 0
    assert "Maximum cost" in capsys.readouterr().out


def test_score_counts_recall_rejections_and_cost(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    monkeypatch.chdir(ROOT)
    main(["--log-level", "WARNING", "demo", "--runs-dir", str(tmp_path)])
    capsys.readouterr()
    store = Store.open(tmp_path, next(tmp_path.glob("*.db")).stem)
    expected = load_expected(ROOT / "eval" / "expected.json")["profiles"]["metal-atolyesi.json"]
    keys = [o["key"] for o in expected["obligations"]]
    m = score(store, "metal-atolyesi.json", keys, wall_s=1.0)
    # the scripted demo cites 16925:12, 6331:10, 6331:20, 6698:10 and 6698:16 (all expected)
    assert (m.cited_expected, m.expected) == (5, len(keys))
    assert m.findings == 5 and m.record_calls == 6 and m.rejections == 1
    assert m.verified_rate == round(5 / 6, 3)
    assert m.turns == 11 and m.cost_usd > 0
    assert "| metal-atolyesi.json |" in markdown_table([m])


def test_cli_run_and_resume_with_injected_clients(tmp_path, capsys, monkeypatch):
    """`run` and `resume` exactly as the CLI wires them, with the Claude client and the HTTP RAG client
    replaced by the offline fakes (no network, no API key)."""
    import anthropic
    import pytest

    import mevzuat_agent.rag as rag_module
    from mevzuat_agent.fakes import FakeRag, ScriptedClaude, SimulatedCrash, demo_scripts

    class OfflineRag(FakeRag):
        def __init__(self, base_url, **kw):
            super().__init__()

        async def aclose(self):
            pass

    lead, workers = demo_scripts()
    scripts = {**lead, **workers, "T02": [workers["T02"][0], SimulatedCrash("killed")]}
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: ScriptedClaude(scripts))
    monkeypatch.setattr(rag_module, "HttpRagClient", OfflineRag)
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "none")
    runs = tmp_path / "runs"
    profile = str(ROOT / "profiles" / "metal-atolyesi.json")

    with pytest.raises(SimulatedCrash):
        main(["--log-level", "WARNING", "run", profile, "--runs-dir", str(runs), "--max-parallel", "1"])
    run_id = next(runs.glob("*.db")).stem
    assert main(["status", run_id, "--runs-dir", str(runs), "--json"]) == 0
    before = {t["task_id"]: t["status"] for t in json.loads(capsys.readouterr().out)["tasks"]}
    assert before["T01"] == "done" and before["T02"] == "running" and before["T03"] in ("pending", "running")

    # after the "restart" the client answers from where each conversation stands
    rest = {"report": lead["report"], "T02": workers["T02"][1:], "T03": workers["T03"]}
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: ScriptedClaude(rest))

    assert (
        main(["--log-level", "WARNING", "resume", run_id, "--runs-dir", str(runs), "--budget-usd", "6"]) == 0
    )
    assert "[6331 md. 20/1]" in capsys.readouterr().out
    store = Store.open(runs, run_id)
    assert store.run()["status"] == "completed" and len(store.findings()) == 5
    assert AgentConfig.model_validate_json(store.run()["config_json"]).budget_usd == 6
