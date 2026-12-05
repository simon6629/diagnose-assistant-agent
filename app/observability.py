"""OpenTelemetry tracing setup (Console + OTLP HTTP export) and node-level telemetry."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

_TRACING_INITIALIZED = False


def setup_tracing(
    service_name: str = "diagnose-assistant-agent",
    console_export: bool = False,
    otlp_endpoint: str | None = None,
) -> None:
    """Initialize OpenTelemetry TracerProvider once at application startup.

    Supports local console debugging and production OTLP HTTP export
    (compatible with Arize Phoenix, Langfuse OTLP, Jaeger, and Azure Monitor).
    """
    global _TRACING_INITIALIZED
    if _TRACING_INITIALIZED:
        return

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if console_export:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    if otlp_endpoint and otlp_endpoint.strip():
        exporter = OTLPSpanExporter(endpoint=otlp_endpoint.strip())
        provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _TRACING_INITIALIZED = True


def get_tracer(name: str = "diagnose_assistant_agent") -> trace.Tracer:
    return trace.get_tracer(name)


@asynccontextmanager
async def trace_node(
    node_name: str,
    attributes: dict[str, Any] | None = None,
) -> AsyncIterator[trace.Span]:
    """Async span wrapper that records node latency (ms) and custom telemetry attributes."""
    tracer = get_tracer()
    start = time.perf_counter()
    with tracer.start_as_current_span(f"agent.node.{node_name}") as span:
        span.set_attribute("agent.node", node_name)
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, value)
        try:
            yield span
        finally:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            span.set_attribute("agent.latency_ms", elapsed_ms)


def record_token_usage(span: trace.Span, usage: Any) -> None:
    """Attach LLM prompt/completion/total token counts to the active OpenTelemetry span."""
    if not usage:
        return
    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)
    total_tokens = getattr(usage, "total_tokens", None)
    if prompt_tokens is not None:
        span.set_attribute("llm.prompt_tokens", int(prompt_tokens))
    if completion_tokens is not None:
        span.set_attribute("llm.completion_tokens", int(completion_tokens))
    if total_tokens is not None:
        span.set_attribute("llm.total_tokens", int(total_tokens))
