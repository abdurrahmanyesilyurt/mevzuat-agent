"""OpenTelemetry tracing and structured JSON logs.

Span tree: ``agent.run`` → ``agent.task`` → ``chat <model>`` / ``execute_tool <name>``, with the GenAI
semantic convention attributes (``gen_ai.request.model``, ``gen_ai.usage.input_tokens``, ...) and the cost of
each call.
Spans go to the console (stderr) by default and to OTLP/HTTP when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set;
``OTEL_TRACES_EXPORTER=none`` turns them off. The Anthropic SDK adds its own ``anthropic.messages.create``
span under each ``chat`` span when the real client is used.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sys
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

from . import __version__

SERVICE_NAME = "mevzuat-agent"


def tracer() -> trace.Tracer:
    return trace.get_tracer("mevzuat_agent", __version__)


def setup_tracing(exporter: str | None = None) -> TracerProvider | None:
    """Register a global tracer provider. Returns it so the caller can flush it on exit."""
    mode = (exporter or os.environ.get("OTEL_TRACES_EXPORTER") or "").lower()
    if not mode:
        mode = "otlp" if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") else "console"
    if mode == "none":
        return None
    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", SERVICE_NAME)})
    provider = TracerProvider(resource=resource)
    if mode == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        console = ConsoleSpanExporter(out=sys.stderr, formatter=lambda span: span.to_json(indent=None) + "\n")
        provider.add_span_processor(SimpleSpanProcessor(console))
    trace.set_tracer_provider(provider)
    return provider


_STANDARD = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the active trace and span ids for correlation."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": dt.datetime.fromtimestamp(record.created, dt.UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD and not key.startswith("_"):
                entry[key] = value
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            entry["trace_id"] = f"{ctx.trace_id:032x}"
            entry["span_id"] = f"{ctx.span_id:016x}"
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpx2", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
