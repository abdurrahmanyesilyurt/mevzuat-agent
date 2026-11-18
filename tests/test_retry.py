"""Bounded exponential backoff with jitter on overload, rate limits and connection errors."""

import asyncio

import anthropic
import httpx2
from conftest import simple_worker

from mevzuat_agent.fakes import FakeRag, ScriptedClaude
from mevzuat_agent.orchestrator import Orchestrator

URL = "https://api.anthropic.com/v1/messages"


def status_error(cls, code: int, error_type: str, headers: dict | None = None):
    response = httpx2.Response(code, headers=headers or {}, request=httpx2.Request("POST", URL))
    return cls(error_type, response=response, body={"type": "error", "error": {"type": error_type}})


def test_overloaded_529_is_retried_then_succeeds(make_pipeline):
    overloaded = status_error(anthropic.OverloadedError, 529, "overloaded_error")
    pipe = make_pipeline(["Risk"], {"T01": [overloaded, overloaded, *simple_worker()]})
    result = pipe.run()
    assert result.status == "completed"
    # equal jitter with rng=0.5: base 1 s → 0.75 s, then 2 s → 1.5 s
    assert pipe.sleeps == [0.75, 1.5]
    attempts = pipe.store.conn.execute(
        "SELECT attempts FROM model_calls WHERE task_id='T01' ORDER BY id"
    ).fetchall()
    assert [a[0] for a in attempts] == [3, 1, 1]
    assert pipe.store.task_stats()["T01"]["retries"] == 2


def test_rate_limit_waits_at_least_retry_after(make_pipeline):
    limited = status_error(anthropic.RateLimitError, 429, "rate_limit_error", {"retry-after": "7"})
    pipe = make_pipeline(["Risk"], {"T01": [limited, *simple_worker()]})
    assert pipe.run().status == "completed"
    assert pipe.sleeps == [7.0]


def test_connection_errors_are_retried(make_pipeline):
    request = httpx2.Request("POST", URL)
    pipe = make_pipeline(
        ["Risk"],
        {
            "T01": [
                anthropic.APITimeoutError(request),
                anthropic.APIConnectionError(request=request),
                *simple_worker(),
            ]
        },
    )
    assert pipe.run().status == "completed"
    assert len(pipe.sleeps) == 2


def test_retries_are_bounded(make_pipeline):
    overloaded = status_error(anthropic.OverloadedError, 529, "overloaded_error")
    pipe = make_pipeline(["Risk"], {"T01": [overloaded] * 3}, retry_attempts=3)
    result = pipe.run()
    task = pipe.store.task("T01")
    assert task.status == "failed" and "3 denemeden" in task.reason
    assert len(pipe.sleeps) == 2 and result.status == "partial"


def test_bad_request_is_not_retried(make_pipeline):
    bad = status_error(anthropic.BadRequestError, 400, "invalid_request_error")
    pipe = make_pipeline(["Risk"], {"T01": [bad]})
    pipe.run()
    task = pipe.store.task("T01")
    assert task.status == "failed" and "400" in task.reason and pipe.sleeps == []


def test_spend_limit_is_not_retried(make_pipeline):
    capped = status_error(anthropic.EnforcedSpendLimitReachedError, 429, "rate_limit_error")
    pipe = make_pipeline(["Risk"], {"T01": [capped]})
    pipe.run()
    assert "harcama limiti" in pipe.store.task("T01").reason and pipe.sleeps == []


def test_a_failed_task_resumes_after_the_outage(make_pipeline, tmp_path):
    overloaded = status_error(anthropic.OverloadedError, 529, "overloaded_error")
    pipe = make_pipeline(["Risk"], {"T01": [overloaded] * 2}, retry_attempts=2)
    assert pipe.run().status == "partial"

    assert pipe.store.tasks("reporter") == []  # no findings, so no lead call for the report
    resumed = Orchestrator.load(
        tmp_path / "runs",
        "test-run",
        lead_client=pipe.lead,
        worker_client=ScriptedClaude({"T01": simple_worker()}),
        rag=FakeRag(),
    )
    result = asyncio.run(resumed.run())
    assert result.status == "completed" and resumed.store.task("T01").status == "done"
    assert [t.task_id for t in resumed.store.tasks("reporter")] == ["report"]
