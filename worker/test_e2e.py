"""worker.py as a real process: real models, real signals."""

import base64
import os
import signal
import subprocess
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest

from conftest import TOKEN, free_port, wait_for
from export_onnx import ensure_exported

WORKER = Path(__file__).with_name("worker.py")
WINDOWS = sys.platform == "win32"


@pytest.fixture
def spawn(plane, tmp_path):
    processes = []

    def start(**extra):
        port = free_port()
        env = {
            **os.environ,
            "RELAY_URL": plane.url,
            "RELAY_WORKER_TOKEN": TOKEN,
            "RELAY_WORKER_ID": "w-e2e",
            "RELAY_METRICS_PORT": str(port),
            "HF_HUB_OFFLINE": "1",
            **extra,
        }
        env.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
        log = open(tmp_path / "worker.log", "w+")  # noqa: SIM115  (closed below)
        process = subprocess.Popen(
            [sys.executable, str(WORKER)],
            env=env,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
        )
        processes.append((process, log))
        return process, f"http://127.0.0.1:{port}"

    yield start
    for process, log in processes:
        if process.poll() is None:
            process.kill()
            process.wait(10)
        log.seek(0)
        print(log.read())
        log.close()


def test_real_process_serves_batches_and_shuts_down_on_signal(plane, spawn):
    plane.add_batch(["What is a distributed system?", ""], batch_id="b-embed")
    plane.add_batch(["I loved every minute of it.", "What a dreadful mess."], "b-class", model="sst2")
    process, url = spawn(RELAY_MODELS="minilm,sst2")
    wait_for(lambda: len(plane.bodies("complete")) == 2, timeout=60)

    embed, classify = plane.bodies("complete")
    vector = np.frombuffer(base64.b64decode(embed["results"][0]["vector_b64"]), dtype="<f4")
    assert vector.shape == (384,) and abs(np.linalg.norm(vector) - 1) < 1e-5
    assert embed["results"][1]["error"]["code"] == "invalid_input"
    assert [r["label"] for r in classify["results"]] == ["POSITIVE", "NEGATIVE"]
    assert all(r["score"] > 0.99 for r in classify["results"])
    for path in ("/healthz", "/readyz", "/metrics"):
        assert httpx.get(url + path, trust_env=False).status_code == 200

    # A batch big enough to still be running when the signal arrives.
    plane.add_batch(["the scheduler forms a batch when a worker claims it " * 30] * 64, "b-last")
    wait_for(lambda: any(b["batch_id"] == "b-last" for b in plane.bodies("heartbeat")), timeout=30)
    assert len(plane.bodies("complete")) == 2
    process.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGTERM)
    assert process.wait(timeout=30) == 0
    assert plane.bodies("complete")[-1]["batch_id"] == "b-last"
    assert plane.names()[-1] == "heartbeat" and plane.bodies("heartbeat")[-1]["status"] == "offline"


@pytest.mark.parametrize("runtime", ["onnx", "onnx-int8"])
def test_real_process_serves_on_onnx_runtime(plane, spawn, runtime):
    ensure_exported()
    plane.add_batch(["What is a distributed system?"], batch_id="b-embed")
    plane.add_batch(["I loved every minute of it.", "What a dreadful mess."], "b-class", model="sst2")
    spawn(RELAY_MODELS="minilm,sst2", RELAY_RUNTIME=runtime)
    wait_for(lambda: len(plane.bodies("complete")) == 2, timeout=60)

    assert plane.bodies("register")[0]["runtime"] == runtime
    embed, classify = plane.bodies("complete")
    vector = np.frombuffer(base64.b64decode(embed["results"][0]["vector_b64"]), dtype="<f4")
    assert vector.shape == (384,) and abs(np.linalg.norm(vector) - 1) < 1e-5
    assert [r["label"] for r in classify["results"]] == ["POSITIVE", "NEGATIVE"]


def test_fault_injection_crashes_before_completing_the_nth_batch(plane, spawn):
    plane.add_batch(["one"], batch_id="b-1")
    plane.add_batch(["two"], batch_id="b-2")
    process, _ = spawn(RELAY_FAULT_CRASH_AFTER="2")
    assert process.wait(timeout=60) == 1
    assert [b["batch_id"] for b in plane.bodies("complete")] == ["b-1"]
    assert not plane.bodies("fail")
