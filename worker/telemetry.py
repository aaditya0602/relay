"""Prometheus metrics, health endpoints and OpenTelemetry setup."""

import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

BATCHES = Counter("relay_worker_batches", "Batches run by this worker.", ["model", "outcome"])
EXECUTION = Histogram(
    "relay_worker_execution_seconds",
    "Model execution time per batch.",
    ["model", "stage"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
READY = Gauge("relay_worker_ready", "1 once models are warm and the worker is registered.")

# Does nothing until setup_tracing installs a provider.
tracer = trace.get_tracer("relay.worker")


def setup_tracing(worker_id: str):
    """Exports spans when OTEL_EXPORTER_OTLP_ENDPOINT is set. Returns a function that flushes them."""
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return lambda: None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {
            "service.name": os.environ.get("OTEL_SERVICE_NAME", "relay-worker"),
            "service.instance.id": worker_id,
        }
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return provider.shutdown


def serve(port: int, healthy, ready) -> ThreadingHTTPServer:
    """Serves /healthz, /readyz and /metrics from a background thread; healthy and ready return bools."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            content_type = "text/plain; charset=utf-8"
            if self.path == "/metrics":
                status, body, content_type = 200, generate_latest(), CONTENT_TYPE_LATEST
            elif self.path in ("/healthz", "/readyz"):
                ok = healthy() if self.path == "/healthz" else ready()
                status, body = (200, b"ok\n") if ok else (503, b"unavailable\n")
            else:
                status, body = 404, b"not found\n"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # probes would otherwise flood the log
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
