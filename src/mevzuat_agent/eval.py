"""Evaluation: run every profile, then score the runs against ``eval/expected.json``.

Metrics per profile: obligation recall (share of expected article keys cited by at least one verified
finding), verified-finding rate (accepted record_finding calls / all record_finding calls), verifier
rejections, model turns, tokens, cost and wall time. ``--dry-run`` makes no calls and prints the call
bounds and the maximum cost implied by the budgets.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .budget import Budget
from .config import AgentConfig, RoleConfig
from .profile import CompanyProfile, load_profile
from .prompts import PLANNER_SYSTEM, REPORTER_SYSTEM, WORKER_SYSTEM, planner_message, worker_message
from .store import Store
from .tools import PLANNER_TOOLS, REPORTER_TOOLS, WORKER_TOOLS

CHARS_PER_TOKEN = 3
REPORT_FINDINGS_CHARS = 40 * 1500  # dry-run assumption for the report prompt: up to 40 findings


def load_expected(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class Metrics:
    profile: str
    run_id: str
    status: str
    expected: int
    cited_expected: int
    recall: float
    missed: list[str]
    findings: int
    record_calls: int
    verified_rate: float
    rejections: int
    turns: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    wall_s: float


def score(store: Store, profile: str, expected_keys: list[str], wall_s: float) -> Metrics:
    findings = store.findings()
    cited = {f"{c['doc_id']}:{c['article']}" for f in findings for c in f["citations"]}
    stats = store.task_stats().values()
    record_calls = sum(s.get("record_calls", 0) for s in stats)
    hits = [k for k in expected_keys if k in cited]
    return Metrics(
        profile=profile,
        run_id=store.run_id,
        status=store.run()["status"],
        expected=len(expected_keys),
        cited_expected=len(hits),
        recall=round(len(hits) / len(expected_keys), 3) if expected_keys else 0.0,
        missed=[k for k in expected_keys if k not in cited],
        findings=len(findings),
        record_calls=record_calls,
        verified_rate=round(len(findings) / record_calls, 3) if record_calls else 0.0,
        rejections=sum(s.get("rejected", 0) for s in stats),
        turns=sum(s.get("turns", 0) for s in stats),
        input_tokens=sum(s.get("input_tokens", 0) for s in stats),
        output_tokens=sum(s.get("output_tokens", 0) for s in stats),
        cost_usd=round(sum(s.get("cost_usd", 0.0) for s in stats), 4),
        wall_s=round(wall_s, 1),
    )


def markdown_table(rows: list[Metrics]) -> str:
    lines = [
        "| Profile | Recall | Verified-finding rate | Rejections | Turns | Tokens in / out | Cost "
        "| Wall time | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lines.append(
            f"| {m.profile} | {m.recall:.2f} ({m.cited_expected}/{m.expected}) | {m.verified_rate:.2f} | "
            f"{m.rejections} | {m.turns} | {m.input_tokens:,} / {m.output_tokens:,} | ${m.cost_usd:.2f} | "
            f"{m.wall_s:.0f} s | {m.status} |"
        )
    return "\n".join(lines)


# --- dry run -------------------------------------------------------------------------------------------


def _tokens(*parts: Any) -> int:
    return len(json.dumps(parts, ensure_ascii=False)) // CHARS_PER_TOKEN + 1


def worst_case_usd(role: RoleConfig, base_tokens: int, growth_tokens: int) -> float:
    """Every turn uses its whole output limit and every tool result its whole size limit."""
    budget = Budget(1e9, 10**12)
    return sum(
        budget.worst_case(role.model, base_tokens + turn * growth_tokens, role.max_tokens).usd
        for turn in range(role.max_turns)
    )


def dry_run(profiles: dict[str, CompanyProfile], expected: dict[str, Any], config: AgentConfig) -> str:
    growth = (
        config.worker.max_tokens
        + config.max_tool_calls_per_turn * config.max_tool_result_chars // CHARS_PER_TOKEN
    )
    lines = [
        "Dry run: no API calls are made.",
        f"Models: lead {config.planner.model} (effort {config.planner.effort}), "
        f"sub-agents {config.worker.model} (effort {config.worker.effort}), "
        f"max_tokens {config.worker.max_tokens}.",
        f"Per run: budget ${config.budget_usd:.2f} / {config.budget_tokens:,} tokens, enforced before "
        f"every call; up to {config.max_tasks} sub-agents, {config.max_parallel} at a time, "
        f"{config.worker.max_turns} turns each.",
        "Worst case assumes every call uses max_tokens and every turn returns "
        f"{config.max_tool_calls_per_turn} "
        f"tool results of {config.max_tool_result_chars:,} characters ({CHARS_PER_TOKEN} chars/token).",
        "",
        "| Profile | Expected obligations | Planner calls | Sub-agent calls | Report calls "
        "| Uncapped worst case | Max cost (capped) |",
        "|---|---|---|---|---|---|---|",
    ]
    total = 0.0
    for name, profile in profiles.items():
        planner_base = _tokens(PLANNER_SYSTEM, PLANNER_TOOLS, planner_message(profile, config.max_tasks))
        worker_base = _tokens(
            WORKER_SYSTEM, WORKER_TOOLS, worker_message("T01", "x" * 80, "x" * 400, profile)
        )
        report_base = (
            _tokens(REPORTER_SYSTEM, REPORTER_TOOLS, profile.to_prompt())
            + REPORT_FINDINGS_CHARS // CHARS_PER_TOKEN
        )
        lead_growth = config.planner.max_tokens + 1000
        uncapped = (
            worst_case_usd(config.planner, planner_base, lead_growth)
            + config.max_tasks * worst_case_usd(config.worker, worker_base, growth)
            + worst_case_usd(config.reporter, report_base, lead_growth)
        )
        capped = min(uncapped, config.budget_usd)
        total += capped
        n_expected = len(expected["profiles"].get(name, {}).get("obligations", []))
        lines.append(
            f"| {name} | {n_expected} | ≤{config.planner.max_turns} | "
            f"≤{config.max_tasks}×{config.worker.max_turns} = {config.max_tasks * config.worker.max_turns} | "
            f"≤{config.reporter.max_turns} | ${uncapped:,.2f} | ${capped:.2f} |"
        )
    lines += ["", f"Maximum cost for all {len(profiles)} profiles: ${total:.2f} (sum of the per-run caps)."]
    return "\n".join(lines)


def load_profiles(profiles_dir: str | Path, expected: dict[str, Any]) -> dict[str, CompanyProfile]:
    return {name: load_profile(Path(profiles_dir) / name) for name in expected["profiles"]}


async def run_eval(
    profiles: dict[str, CompanyProfile],
    expected: dict[str, Any],
    config: AgentConfig,
    runs_dir: Path,
    make_orchestrator: Callable[[CompanyProfile], Any],
) -> list[Metrics]:
    """Live: one full run per profile, one after another (each run is parallel inside)."""
    rows = []
    for name, profile in profiles.items():
        orchestrator = make_orchestrator(profile)
        started = time.perf_counter()
        await orchestrator.run()
        keys = [o["key"] for o in expected["profiles"][name]["obligations"]]
        rows.append(score(orchestrator.store, name, keys, time.perf_counter() - started))
    return rows


def write_results(rows: list[Metrics], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(
        json.dumps([asdict(r) for r in rows], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
