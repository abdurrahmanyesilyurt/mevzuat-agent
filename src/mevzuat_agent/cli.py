"""Command line: run, resume, status, report, eval, demo."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .orchestrator import Orchestrator, RunResult
from .profile import load_profile
from .report import TASK_STATUS
from .store import Store
from .telemetry import setup_logging, setup_tracing


def _budget_flags(p: argparse.ArgumentParser, *, defaults: bool) -> None:
    d = AgentConfig()
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--rag-url", default=d.rag_url if defaults else None, help="mevzuat-rag base URL")
    p.add_argument("--max-parallel", type=int, default=d.max_parallel if defaults else None)
    p.add_argument("--budget-usd", type=float, default=d.budget_usd if defaults else None)
    p.add_argument("--budget-tokens", type=int, default=d.budget_tokens if defaults else None)
    if defaults:
        p.add_argument("--max-turns", type=int, default=d.worker.max_turns, help="per sub-agent")
        p.add_argument("--max-tasks", type=int, default=d.max_tasks)


def _config(args: argparse.Namespace) -> AgentConfig:
    base = AgentConfig()
    return AgentConfig(
        worker=base.worker.model_copy(update={"max_turns": args.max_turns}),
        max_parallel=args.max_parallel,
        max_tasks=args.max_tasks,
        budget_usd=args.budget_usd,
        budget_tokens=args.budget_tokens,
        rag_url=args.rag_url,
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="mevzuat-agent", description=__doc__)
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="audit a company profile (calls Claude and mevzuat-rag)")
    p.add_argument("profile", type=Path)
    _budget_flags(p, defaults=True)

    p = sub.add_parser("resume", help="continue every unfinished task of a run from its checkpoints")
    p.add_argument("run_id")
    _budget_flags(p, defaults=False)

    p = sub.add_parser("status", help="per-task progress, turns, tokens and cost")
    p.add_argument("run_id")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("report", help="print the Markdown report of a run")
    p.add_argument("run_id")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))

    p = sub.add_parser("eval", help="run all profiles and score them against eval/expected.json")
    p.add_argument(
        "--dry-run", action="store_true", help="print planned calls and the max cost; no API calls"
    )
    p.add_argument("--profiles-dir", type=Path, default=Path("profiles"))
    p.add_argument("--expected", type=Path, default=Path("eval/expected.json"))
    p.add_argument("--out", type=Path, default=Path("eval/results"))
    _budget_flags(p, defaults=True)

    p = sub.add_parser(
        "demo", help="offline run with scripted Claude and fixture articles (no key, no server)"
    )
    p.add_argument("--profile", type=Path, default=Path("profiles/metal-atolyesi.json"))
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--max-parallel", type=int, default=AgentConfig().max_parallel)

    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    if args.command == "status":
        return _status(args)
    if args.command == "report":
        store = Store.open(args.runs_dir, args.run_id)
        print(store.run()["report_md"] or "(no report yet: the run has not finished; try `resume`)")
        return 0
    if args.command == "eval" and args.dry_run:
        from .eval import dry_run, load_expected, load_profiles

        expected = load_expected(args.expected)
        print(dry_run(load_profiles(args.profiles_dir, expected), expected, _config(args)))
        return 0

    provider = setup_tracing()
    try:
        return asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        print("interrupted; continue with `mevzuat-agent resume <run_id>`", file=sys.stderr)
        return 130
    finally:
        if provider:
            provider.shutdown()


async def _async_main(args: argparse.Namespace) -> int:
    if args.command == "demo":
        return await _demo(args)

    import anthropic

    from .rag import HttpRagClient

    if args.command == "eval":
        from .eval import load_expected, load_profiles, markdown_table, run_eval, write_results

        config = _config(args)
        expected = load_expected(args.expected)
        client = anthropic.AsyncAnthropic(max_retries=config.sdk_max_retries)
        rag = HttpRagClient(config.rag_url)
        try:
            rows = await run_eval(
                load_profiles(args.profiles_dir, expected),
                expected,
                config,
                args.runs_dir,
                lambda profile: Orchestrator.create(
                    args.runs_dir, profile, config, lead_client=client, worker_client=client, rag=rag
                ),
            )
        finally:
            await rag.aclose()
        print(markdown_table(rows))
        print(f"\nresults: {write_results(rows, args.out)}")
        return 0

    if args.command == "run":
        config = _config(args)
        profile = load_profile(args.profile)
        client = anthropic.AsyncAnthropic(max_retries=config.sdk_max_retries)
        rag = HttpRagClient(config.rag_url)
        orchestrator = Orchestrator.create(
            args.runs_dir, profile, config, lead_client=client, worker_client=client, rag=rag
        )
    else:  # resume
        overrides = {
            "budget_usd": args.budget_usd,
            "budget_tokens": args.budget_tokens,
            "max_parallel": args.max_parallel,
            "rag_url": args.rag_url,
        }
        saved = AgentConfig.model_validate_json(Store.open(args.runs_dir, args.run_id).run()["config_json"])
        client = anthropic.AsyncAnthropic(max_retries=saved.sdk_max_retries)
        rag = HttpRagClient(args.rag_url or saved.rag_url)
        orchestrator = Orchestrator.load(
            args.runs_dir, args.run_id, overrides=overrides, lead_client=client, worker_client=client, rag=rag
        )
    print(f"run {orchestrator.store.run_id} → {orchestrator.store.path}", file=sys.stderr)
    try:
        result = await orchestrator.run()
    except anthropic.AnthropicError as exc:  # credentials missing and similar setup errors
        print(f"Claude is not configured: {exc}", file=sys.stderr)
        return 2
    finally:
        await rag.aclose()
    return _print_result(result)


async def _demo(args: argparse.Namespace) -> int:
    from .fakes import FakeRag, ScriptedClaude, demo_scripts

    lead_scripts, worker_scripts = demo_scripts()
    config = AgentConfig(max_parallel=args.max_parallel)
    orchestrator = Orchestrator.create(
        args.runs_dir,
        load_profile(args.profile),
        config,
        lead_client=ScriptedClaude(lead_scripts),
        worker_client=ScriptedClaude(worker_scripts, delay=0.05),
        rag=FakeRag(delay=0.02),
    )
    print(f"demo run {orchestrator.store.run_id} (scripted Claude, fixture articles)", file=sys.stderr)
    return _print_result(await orchestrator.run())


def _print_result(result: RunResult) -> int:
    print(result.report_md)
    print(f"status: {result.status} · report: {result.report_path}", file=sys.stderr)
    return 0 if result.status == "completed" else 1


def _status(args: argparse.Namespace) -> int:
    store = Store.open(args.runs_dir, args.run_id)
    run = store.run()
    stats = store.task_stats()
    tasks = store.tasks()
    spent, tokens = store.spend()
    config = AgentConfig.model_validate_json(run["config_json"])
    data: dict[str, Any] = {
        "run_id": store.run_id,
        "status": run["status"],
        "note": run["note"],
        "spent_usd": round(spent, 4),
        "budget_usd": config.budget_usd,
        "tokens": tokens,
        "budget_tokens": config.budget_tokens,
        "tasks": [
            {
                "task_id": t.task_id,
                "role": t.role,
                "title": t.title,
                "status": t.status,
                "reason": t.reason,
                **stats.get(t.task_id, {}),
            }
            for t in tasks
        ],
    }
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print(
        f"run {store.run_id}: {run['status']} · ${spent:.4f} of ${config.budget_usd:.2f} · {tokens:,} tokens"
    )
    if run["note"]:
        print(f"note: {run['note']}")
    print(
        f"{'task':<9}{'status':<15}{'turns':>6}{'tokens in':>11}{'out':>8}{'cost':>10}{'finds':>7}"
        f"{'rej':>5}  title"
    )
    for t in data["tasks"]:
        print(
            f"{t['task_id']:<9}{TASK_STATUS.get(t['status'], t['status']):<15}{t.get('turns', 0):>6}"
            f"{t.get('input_tokens', 0):>11,}{t.get('output_tokens', 0):>8,}{t.get('cost_usd', 0.0):>10.4f}"
            f"{t.get('findings', 0):>7}{t.get('rejected', 0):>5}  {t['title']}"
            + (f"  ({t['reason']})" if t["reason"] and t["status"] != "done" else "")
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
