"""The real ``anthropic.AsyncAnthropic`` client end to end, against a mock HTTP transport.

Nothing leaves the process: the transport answers with scripted Messages API JSON. This checks what the
scripted fake cannot: that the SDK accepts every request field we send (betas, fallbacks, output_config,
strict tools, top-level cache_control), what goes over the wire, and that real ``BetaMessage`` objects
flow through the loop and back into the next request unchanged.
"""

import asyncio
import json

import anthropic
import httpx2

from mevzuat_agent.config import AgentConfig
from mevzuat_agent.fakes import FakeRag, demo_scripts, route_of
from mevzuat_agent.llm import dump_block
from mevzuat_agent.orchestrator import Orchestrator


def message_json(response, request_body):
    return {
        "id": response.id,
        "type": "message",
        "role": "assistant",
        "model": request_body["model"],
        "content": [dump_block(b) for b in response.content],
        "stop_reason": response.stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1200, "output_tokens": 300},
    }


def test_full_run_through_the_real_sdk(tmp_path, profile):
    lead_scripts, worker_scripts = demo_scripts()
    scripts = {**lead_scripts, **worker_scripts}
    wire = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        wire.append((request, body))
        step = scripts[route_of(body)].pop(0)
        if callable(step):
            step = step(body)
        return httpx2.Response(200, json=message_json(step, body))

    client = anthropic.AsyncAnthropic(
        api_key="test-key-not-real",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    orch = Orchestrator.create(
        tmp_path,
        profile,
        AgentConfig(),
        run_id="sdk",
        lead_client=client,
        worker_client=client,
        rag=FakeRag(),
    )
    result = asyncio.run(orch.run())
    assert result.status == "completed"
    assert len(orch.store.findings()) == 5 and len(wire) == 11

    for request, body in wire:
        assert request.url.path == "/v1/messages"
        assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]
        assert body["fallbacks"] == "default"
        assert body["tool_choice"] == {"type": "auto"}
        assert body["cache_control"] == {"type": "ephemeral"}
        assert body["max_tokens"] == 16000
        assert body["output_config"]["effort"] in ("high", "medium")
        assert not {"temperature", "top_p", "top_k", "betas"} & set(body)  # betas travel as a header
        assert all(t["strict"] is True for t in body["tools"])

    # a real BetaMessage (thinking block with signature) came back and was replayed byte for byte
    t01 = [body for _, body in wire if route_of(body) == "T01"]
    first_reply = t01[1]["messages"][1]
    assert first_reply["role"] == "assistant" and first_reply["content"][0]["type"] == "thinking"
    stored = orch.store.messages("T01")[1].content
    assert json.dumps(stored, ensure_ascii=False) == json.dumps(first_reply["content"], ensure_ascii=False)
