"""Span tree run → task → model call / tool call, GenAI attributes and JSON logs."""

import json
import logging

import pytest
from conftest import simple_worker
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from mevzuat_agent.telemetry import JsonFormatter

EXPORTER = InMemorySpanExporter()


@pytest.fixture
def spans():
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    if not getattr(provider, "_test_exporter", False):
        provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
        provider._test_exporter = True
    EXPORTER.clear()
    return EXPORTER


def test_span_tree_and_genai_attributes(make_pipeline, spans):
    pipe = make_pipeline(["Risk"], {"T01": simple_worker()})
    pipe.run()
    finished = spans.get_finished_spans()
    by_id = {s.context.span_id: s for s in finished}

    def parent(span):
        return by_id[span.parent.span_id] if span.parent else None

    run = next(s for s in finished if s.name == "agent.run")
    tasks = [s for s in finished if s.name == "agent.task"]
    chats = [s for s in finished if s.name.startswith("chat ")]
    tools = [s for s in finished if s.name.startswith("execute_tool ")]
    assert {t.attributes["mevzuat_agent.task_id"] for t in tasks} == {"plan", "T01", "report"}
    assert all(parent(t) is run for t in tasks)
    assert all(parent(c).name == "agent.task" for c in chats)
    assert all(parent(t).name == "agent.task" for t in tools)
    assert len({s.context.trace_id for s in finished if s.name != "agent.run" or s is run}) == 1

    chat = next(c for c in chats if c.attributes["mevzuat_agent.task_id"] == "T01")
    assert chat.name == "chat claude-sonnet-5-5"
    attrs = chat.attributes
    assert attrs["gen_ai.request.model"] == "claude-sonnet-5-5"
    assert attrs["gen_ai.usage.input_tokens"] > 0 and attrs["gen_ai.usage.output_tokens"] > 0
    assert attrs["mevzuat_agent.cost_usd"] > 0
    record = next(t for t in tools if t.attributes["gen_ai.tool.name"] == "record_finding")
    assert record.attributes["mevzuat_agent.verifier_rejected"] is False


def test_json_log_lines_carry_extras_and_trace_ids(spans):
    record = logging.LogRecord("mevzuat_agent", logging.INFO, __file__, 1, "model turn", None, None)
    record.task_id, record.turn = "T01", 2
    with trace.get_tracer("test").start_as_current_span("x"):
        line = json.loads(JsonFormatter().format(record))
    assert line["msg"] == "model turn" and line["task_id"] == "T01" and line["turn"] == 2
    assert len(line["trace_id"]) == 32 and len(line["span_id"]) == 16
