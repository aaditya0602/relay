import base64
import threading
import time

import httpx
import numpy as np
import pytest

import worker as worker_module
from conftest import TOKEN, FakeControlPlane, Wrapped, free_port, wait_for


def decode(result):
    return np.frombuffer(base64.b64decode(result["vector_b64"]), dtype="<f4")


def local(worker, path):
    return httpx.get(f"http://127.0.0.1:{worker.server.server_address[1]}{path}", trust_env=False)


def test_registers_after_server_errors(plane, start_worker):
    plane.fail_next("register", 503, 500, 401)
    worker, _ = start_worker(plane.url)
    wait_for(lambda: worker.registered)
    assert plane.names().count("register") == 4
    body = plane.bodies("register")[-1]
    assert body["worker_id"] == "w-test" and body["device"] == "cpu" and body["runtime"] == "torch"
    assert body["models"] == [
        {"name": "minilm", "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", "kind": "embedding"}
    ]
    assert all(auth == f"Bearer {TOKEN}" for _, _, auth in plane.calls)


def test_waits_for_an_unreachable_server_while_staying_healthy(start_worker):
    port = free_port()
    worker, _ = start_worker(f"http://127.0.0.1:{port}")
    wait_for(lambda: worker.server)
    time.sleep(1)
    assert local(worker, "/healthz").status_code == 200
    assert local(worker, "/readyz").status_code == 503
    plane = FakeControlPlane(port)
    try:
        wait_for(lambda: worker.registered)
        assert local(worker, "/readyz").status_code == 200
        worker.stop()
        wait_for(lambda: "offline" in [b["status"] for b in plane.bodies("heartbeat")])
    finally:
        plane.close()


def test_shutdown_while_unreachable_is_prompt(start_worker):
    worker, thread = start_worker(f"http://127.0.0.1:{free_port()}")
    wait_for(lambda: worker.server)
    time.sleep(0.5)
    worker.stop()
    thread.join(timeout=6)
    assert not thread.is_alive()


def test_registers_again_when_claim_says_unknown_worker(plane, start_worker):
    plane.fail_next("claim", 404)
    plane.add_batch(["after restart"])
    start_worker(plane.url)
    wait_for(lambda: plane.bodies("complete"))
    assert plane.names().count("register") == 2


def test_registers_again_when_heartbeat_says_unknown_worker(plane, start_worker):
    plane.fail_next("heartbeat", 404)
    start_worker(plane.url)
    wait_for(lambda: plane.names().count("register") == 2)


def test_heartbeats_carry_batch_id_during_a_slow_batch(plane, start_worker, minilm):
    plane.add_batch(["slow"], batch_id="b-slow")
    start_worker(plane.url, Wrapped(minilm, lambda: time.sleep(1)))
    wait_for(lambda: plane.bodies("complete"))
    beats = [b for b in plane.bodies("heartbeat") if b["batch_id"] == "b-slow"]
    assert len(beats) >= 5
    assert {b["status"] for b in beats} == {"running"}
    assert beats[0]["rss_bytes"] > 0 and beats[0]["cpu_percent"] >= 0
    wait_for(
        lambda: (
            plane.bodies("heartbeat")[-1]["batch_id"] is None
            and plane.bodies("heartbeat")[-1]["status"] == "available"
        )
    )


def test_shutdown_mid_batch_submits_it_then_goes_offline(plane, start_worker, minilm):
    running = threading.Event()

    def slow():
        running.set()
        time.sleep(1)

    plane.add_batch(["finish me"], batch_id="b-last")
    plane.add_batch(["never claimed"], batch_id="b-next")
    worker, thread = start_worker(plane.url, Wrapped(minilm, slow))
    assert running.wait(20)
    worker.stop()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert [b["batch_id"] for b in plane.bodies("complete")] == ["b-last"]
    assert plane.names().count("claim") == 1
    names = plane.names()
    assert names[-1] == "heartbeat" and plane.bodies("heartbeat")[-1]["status"] == "offline"
    assert "draining" in [b["status"] for b in plane.bodies("heartbeat")]


def test_invalid_items_do_not_fail_the_others(plane, start_worker):
    inputs = ["hello", "", "  \n\t", 5, None, "\ud800", "world"]
    plane.add_batch(inputs)
    start_worker(plane.url)
    body = wait_for(lambda: plane.bodies("complete"))[0]
    results = body["results"]
    assert [r["id"] for r in results] == [f"b-1-{i}" for i in range(len(inputs))]
    assert [i for i, r in enumerate(results) if "vector_b64" in r] == [0, 6]
    for r in results[1:6]:
        assert r["error"]["code"] == "invalid_input" and r["error"]["retryable"] is False
    assert body["actual_tokens"] == 6 and body["padded_tokens"] == 6


def test_batch_with_no_valid_items_completes(plane, start_worker):
    plane.add_batch([""])
    start_worker(plane.url)
    body = wait_for(lambda: plane.bodies("complete"))[0]
    assert body["actual_tokens"] == body["padded_tokens"] == 0 and "error" in body["results"][0]


def test_vector_round_trip_and_batch_report(plane, start_worker, minilm):
    texts = ["short", "a noticeably longer sentence about distributed schedulers and leases"]
    plane.add_batch(texts)
    worker, _ = start_worker(plane.url)
    body = wait_for(lambda: plane.bodies("complete"))[0]
    for result, expected in zip(body["results"], minilm.run(texts).results, strict=True):
        vector = decode(result)
        assert vector.shape == (384,)
        np.testing.assert_allclose(vector, expected["vector"], rtol=0, atol=1e-6)
        assert abs(np.linalg.norm(vector) - 1) < 1e-5
    assert body["worker_id"] == "w-test" and body["model_revision"] == minilm.spec.revision
    assert 0 < body["actual_tokens"] < body["padded_tokens"]
    assert body["total_ms"] >= body["infer_ms"] > 0 and body["tokenize_ms"] > 0
    metrics = local(worker, "/metrics").text
    assert 'relay_worker_batches_total{model="minilm",outcome="ok"}' in metrics
    assert 'relay_worker_execution_seconds_count{model="minilm",stage="infer"}' in metrics
    assert "relay_worker_ready 1.0" in metrics
    assert local(worker, "/nothing").status_code == 404


def test_whole_batch_failure_is_reported_and_the_worker_carries_on(plane, start_worker, minilm):
    errors = [RuntimeError("boom"), MemoryError(), RuntimeError("DefaultCPUAllocator: can't allocate memory")]

    def explode():
        if errors:
            raise errors.pop(0)

    for i in range(4):
        plane.add_batch(["text"], batch_id=f"b-{i}")
    start_worker(plane.url, Wrapped(minilm, explode))
    wait_for(lambda: plane.bodies("complete"))
    failures = plane.bodies("fail")
    assert [f["batch_id"] for f in failures] == ["b-0", "b-1", "b-2"]
    assert [f["error"]["code"] for f in failures] == ["worker_error", "out_of_memory", "out_of_memory"]
    assert all(f["error"]["retryable"] and f["worker_id"] == "w-test" for f in failures)
    assert plane.bodies("complete")[0]["batch_id"] == "b-3"


def test_complete_is_retried_on_server_errors(plane, start_worker):
    plane.fail_next("complete", 500, 503)
    plane.add_batch(["retry me"])
    start_worker(plane.url)
    wait_for(lambda: len(plane.bodies("complete")) == 3)
    first, second, third = plane.bodies("complete")
    assert first == second == third


def test_complete_gives_up_after_a_bounded_time(plane, start_worker, monkeypatch):
    monkeypatch.setattr(worker_module, "REPORT_RETRY_S", 0.5)
    plane.fail_next("complete", *[500] * 100)
    plane.add_batch(["doomed"], batch_id="b-doomed")
    plane.add_batch(["next"], batch_id="b-next")
    start_worker(plane.url)
    wait_for(lambda: plane.names().count("claim") >= 3)
    assert "b-next" in [b["batch_id"] for b in plane.bodies("complete")]


def test_health_fails_only_when_the_main_loop_stalls(plane, start_worker):
    worker, _ = start_worker(plane.url)
    wait_for(lambda: worker.registered)
    worker.stop()
    now = time.monotonic()
    worker._busy, worker._progress = True, now - 120
    assert worker.healthy()  # a long batch
    worker._busy = False
    assert not worker.healthy()


@pytest.mark.parametrize("value", ["", "torch", "onnx", "onnx-int8"])
def test_runtime_selection(value):
    config = worker_module.Config.from_env({"RELAY_WORKER_TOKEN": TOKEN, "RELAY_RUNTIME": value})
    assert config.runtime == (value or "torch")


@pytest.mark.parametrize(
    "extra", [{"RELAY_RUNTIME": "tensorrt"}, {"RELAY_RUNTIME": "onnx", "RELAY_DEVICE": "cuda"}]
)
def test_unsupported_runtime_is_refused(extra):
    with pytest.raises(SystemExit, match="RELAY_RUNTIME"):
        worker_module.Config.from_env({"RELAY_WORKER_TOKEN": TOKEN, **extra})


def test_onnx_runtime_allocation_failure_is_out_of_memory():
    error = Exception("[ONNXRuntimeError] : 6 : RUNTIME_EXCEPTION : Failed to allocate memory for buffer")
    assert worker_module.is_out_of_memory(error)
