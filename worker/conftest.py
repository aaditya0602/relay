"""A fake control plane and shared fixtures for the worker tests."""

import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest

from models import MODELS
from runtime import TorchModel
from worker import Config, Worker

TOKEN = "test-token"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(condition, timeout=20.0):
    end = time.monotonic() + timeout
    while not (value := condition()):
        assert time.monotonic() < end, "timed out waiting for a condition"
        time.sleep(0.02)
    return value


class FakeControlPlane:
    """Records every call. Queue batches with add_batch and script failures with fail_next."""

    def __init__(self, port=0, heartbeat_ms=100):
        self.calls = []  # (name, body, authorization)
        self.batches = []
        self.failures = {}  # name -> list of statuses to return before succeeding
        self.heartbeat_ms = heartbeat_ms
        plane = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, payload = plane.handle(
                    self.path.rsplit("/", 1)[-1], body, self.headers["Authorization"]
                )
                data = b"" if payload is None else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def handle(self, name, body, authorization):
        self.calls.append((name, body, authorization))
        if pending := self.failures.get(name):
            status = pending.pop(0)
            code = "unknown_worker" if status == 404 else "internal"
            return status, {"error": {"code": code, "message": "scripted"}}
        if name == "register":
            return 200, {"heartbeat_ms": self.heartbeat_ms, "lease_ms": 10000}
        if name == "claim":
            if self.batches:
                return 200, self.batches.pop(0)
            time.sleep(0.05)
            return 204, None
        if name == "complete":
            return 200, {"accepted": len(body["results"]), "stale": 0}
        return 200, {}

    def fail_next(self, name, *statuses):
        self.failures[name] = list(statuses)

    def add_batch(self, inputs, batch_id="b-1", model="minilm", traceparent=""):
        items = [{"id": f"{batch_id}-{i}", "input": text} for i, text in enumerate(inputs)]
        self.batches.append(
            {
                "batch_id": batch_id,
                "model": model,
                "class": "interactive",
                "lease_ms": 10000,
                "traceparent": traceparent,
                "items": items,
            }
        )

    def names(self):
        return [name for name, _, _ in list(self.calls)]

    def bodies(self, name):
        return [body for n, body, _ in list(self.calls) if n == name]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Wrapped:
    """A real model with a hook that runs before each call, to make batches slow or broken."""

    def __init__(self, model, before=lambda: None):
        self.spec, self.name, self.model, self.before = model.spec, model.name, model, before
        self.armed = False  # the warm-up call must pass through untouched

    def run(self, inputs):
        if self.armed:
            self.before()
        self.armed = True
        return self.model.run(inputs)


@pytest.fixture(scope="session")
def minilm():
    return TorchModel(MODELS["minilm"])


@pytest.fixture
def plane():
    fake = FakeControlPlane()
    yield fake
    fake.close()


@pytest.fixture
def start_worker(minilm):
    started = []

    def start(url, model=None):
        config = Config(url=url, token=TOKEN, models=["minilm"], worker_id="w-test", metrics_port=0)
        worker = Worker(config, models={"minilm": model or minilm})
        thread = threading.Thread(target=worker.run, daemon=True)
        thread.start()
        started.append((worker, thread))
        return worker, thread

    yield start
    for worker, thread in started:
        worker.stop()
        thread.join(timeout=15)
        assert not thread.is_alive()
