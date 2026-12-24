from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import conftest


def test_spans_continue_the_batch_traceparent(plane, start_worker):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    trace_id, parent_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    plane.add_batch(["traced"], traceparent=f"00-{trace_id}-{parent_id}-01")
    start_worker(plane.url)
    conftest.wait_for(lambda: plane.bodies("complete"))
    spans = {
        s.name: s for s in exporter.get_finished_spans() if format(s.context.trace_id, "032x") == trace_id
    }
    assert set(spans) == {"execute", "tokenize", "infer"}
    assert format(spans["execute"].parent.span_id, "016x") == parent_id
    for name in ("tokenize", "infer"):
        assert spans[name].parent.span_id == spans["execute"].context.span_id
