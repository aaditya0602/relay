"""End-to-end checks through the public API of a running stack.

Needs RELAY_URL and RELAY_API_KEYS (client:key,client:key with two clients), for example from .env.
"""

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pytest

if not os.environ.get("RELAY_URL"):
    pytest.skip("RELAY_URL is not set", allow_module_level=True)

KEYS = [pair.split(":", 1)[1] for pair in os.environ["RELAY_API_KEYS"].split(",")]
GOLDEN = json.loads(
    (Path(__file__).parents[1] / "correctness" / "golden_minilm.json").read_text(encoding="utf-8")
)


def client(key):
    return httpx.Client(
        base_url=os.environ["RELAY_URL"],
        headers={"Authorization": f"Bearer {key}"},
        timeout=30,
        trust_env=False,
    )


@pytest.fixture(scope="module")
def api():
    with client(KEYS[0]) as c:
        yield c


def infer(api, text, model="minilm", **extra):
    return api.post("/v1/inference", json={"model": model, "input": text, "timeout_ms": 20000, **extra})


def submit(api, inputs, model="minilm", key=None):
    headers = {"Idempotency-Key": key} if key else {}
    return api.post("/v1/jobs", json={"model": model, "inputs": inputs}, headers=headers)


def wait(api, job_id, limit=90):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        job = api.get(f"/v1/jobs/{job_id}").json()
        if job["finished_at"]:
            return job
        time.sleep(0.2)
    raise AssertionError(f"job did not finish: {job}")


def results(api, job_id, limit):
    after, items = -1, []
    while after is not None:
        page = api.get(f"/v1/jobs/{job_id}/results", params={"after": after, "limit": limit}).json()
        items += page["items"]
        after = page["next_after"]
    return items


def error_code(response):
    body = response.json()["error"]
    assert body["request_id"] == response.headers["X-Request-ID"]
    return response.status_code, body["code"]


def test_embedding_matches_reference(api):
    text, expected = GOLDEN["texts"][0], GOLDEN["embeddings"][0]
    body = infer(api, text).json()
    assert np.abs(np.array(body["embedding"]) - np.array(expected)).max() < 1e-5
    assert body["latency_ms"] >= body["queue_ms"] >= 0


def test_classification(api):
    assert infer(api, "A wonderful, moving film.", "sst2").json()["label"] == "POSITIVE"
    assert infer(api, "A dull and pointless mess.", "sst2").json()["label"] == "NEGATIVE"


def test_concurrent_requests_share_batches(api):
    texts = [f"question number {i}" for i in range(64)]
    with ThreadPoolExecutor(64) as pool:
        bodies = [r.json() for r in pool.map(lambda t: infer(api, t), texts)]
    assert max(b["batch_size"] for b in bodies) > 1
    # Each caller must get the answer to its own question, not a neighbour's.
    for i in (0, 31, 63):
        alone = np.array(infer(api, texts[i]).json()["embedding"])
        assert np.abs(alone - np.array(bodies[i]["embedding"])).max() < 1e-5


def test_job_life_cycle(api):
    inputs = [f"document {i} " + "word " * (i % 40) for i in range(200)]
    key = uuid.uuid4().hex
    first = submit(api, inputs, key=key)
    assert first.status_code == 202
    job_id = first.json()["job_id"]
    again = submit(api, inputs, key=key)
    assert (again.status_code, again.json()["job_id"]) == (200, job_id)
    assert error_code(submit(api, ["other"], key=key)) == (409, "idempotency_conflict")

    job = wait(api, job_id)
    assert (job["state"], job["completed"], job["failed"], job["pending"]) == ("COMPLETED", 200, 0, 0)
    items = results(api, job_id, limit=70)
    assert [i["index"] for i in items] == list(range(200))
    for i in (0, 199):
        alone = np.array(infer(api, inputs[i]).json()["embedding"])
        assert np.abs(alone - np.array(items[i]["embedding"])).max() < 1e-5
    assert error_code(api.post(f"/v1/jobs/{job_id}/cancel")) == (409, "job_finished")


def test_cancel(api):
    job_id = submit(api, ["a fairly long document " * 40] * 3000).json()["job_id"]
    cancelled = api.post(f"/v1/jobs/{job_id}/cancel").json()
    assert (cancelled["state"], cancelled["pending"]) == ("CANCELLED", 0)
    time.sleep(1)
    after = api.get(f"/v1/jobs/{job_id}").json()
    assert after["completed"] == cancelled["completed"]


def test_jobs_are_private(api):
    job_id = submit(api, ["private"]).json()["job_id"]
    with client(KEYS[1]) as other:
        assert error_code(other.get(f"/v1/jobs/{job_id}")) == (404, "not_found")
        assert error_code(other.post(f"/v1/jobs/{job_id}/cancel")) == (404, "not_found")


def test_rejections(api):
    with client("wrong") as stranger:
        assert error_code(infer(stranger, "x")) == (401, "unauthorized")
        assert stranger.post("/internal/workers/claim", json={"worker_id": "x"}).status_code == 401
    assert error_code(infer(api, "x", model="nope")) == (404, "unknown_model")
    assert error_code(infer(api, "   ")) == (400, "invalid_request")
    assert error_code(infer(api, "x" * 40000)) == (413, "too_large")
    assert error_code(infer(api, "x", timeout_ms=1)) == (504, "deadline_exceeded")
