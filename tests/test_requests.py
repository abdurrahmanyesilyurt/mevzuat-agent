"""The request shape the Claude API requires for claude-opus-5-5 / claude-sonnet-5-5."""

import json

from anthropic.types.beta import BetaFallbackBlock
from conftest import messages_of, simple_worker

from mevzuat_agent.config import AgentConfig
from mevzuat_agent.fakes import thinking
from mevzuat_agent.llm import build_request, dump_block
from mevzuat_agent.tools import PLANNER_TOOLS, REPORTER_TOOLS, WORKER_TOOLS


def _objects(schema):
    if schema.get("type") == "object":
        yield schema
        for prop in schema["properties"].values():
            yield from _objects(prop)
    elif schema.get("type") == "array":
        yield from _objects(schema["items"])


def test_tools_are_strict_with_closed_schemas():
    for tool in WORKER_TOOLS + PLANNER_TOOLS + REPORTER_TOOLS:
        assert tool["strict"] is True
        for obj in _objects(tool["input_schema"]):
            assert obj["additionalProperties"] is False
            assert obj["required"] == list(obj["properties"])


def test_request_shape_for_each_role():
    config = AgentConfig()
    for role, model, effort in [
        ("planner", "claude-opus-5-5", "high"),
        ("worker", "claude-sonnet-5-5", "medium"),
    ]:
        request = build_request(config.role(role), "system", WORKER_TOOLS, [{"role": "user", "content": "x"}])
        assert request["model"] == model
        assert request["output_config"] == {"effort": effort}
        assert request["max_tokens"] == 16000
        assert request["tool_choice"] == {"type": "auto"}
        assert request["betas"] == ["server-side-fallback-2026-07-01"]
        assert request["fallbacks"] == "default"
        assert not {"temperature", "top_p", "top_k", "thinking"} & set(request)


def test_every_call_in_a_run_uses_the_required_shape(make_pipeline):
    pipe = make_pipeline(["Risk değerlendirmesi"], {"T01": simple_worker()})
    pipe.run()
    calls = pipe.lead.requests + pipe.worker.requests
    assert len(calls) == 5  # plan, three worker turns, report
    for call in calls:
        r = call.request
        assert r["tool_choice"] == {"type": "auto"} and r["fallbacks"] == "default"
        assert not {"temperature", "top_p", "top_k"} & set(r)
    assert {c.request["model"] for c in pipe.lead.requests} == {"claude-opus-5-5"}
    assert {c.request["model"] for c in pipe.worker.requests} == {"claude-sonnet-5-5"}


def test_fallback_block_keeps_its_wire_name():
    block = BetaFallbackBlock.model_validate(
        {
            "type": "fallback",
            "from": {"model": "claude-sonnet-5-5"},
            "to": {"model": "claude-sonnet-5"},
            "trigger": {"type": "refusal", "category": "cyber"},
        }
    )
    assert "from_" in block.model_dump(mode="json", exclude_none=True)  # the trap
    dumped = dump_block(block)
    assert dumped["from"] == {"model": "claude-sonnet-5-5"} and "from_" not in dumped


def test_thinking_blocks_are_replayed_unchanged(make_pipeline):
    pipe = make_pipeline(["Risk değerlendirmesi"], {"T01": simple_worker()})
    first_turn = pipe.worker.scripts["T01"][0]
    pipe.run()
    second = messages_of(pipe.worker.requests_for("T01")[1])
    replayed = second[1]
    assert replayed["role"] == "assistant"
    assert replayed["content"] == [dump_block(b) for b in first_turn.content]
    assert replayed["content"][0] == {
        "type": "thinking",
        "thinking": "",
        "signature": first_turn.content[0].signature,
    }


def test_dump_block_is_plain_json():
    assert json.loads(json.dumps(dump_block(thinking("abc")))) == {
        "type": "thinking",
        "thinking": "",
        "signature": "abc",
    }
