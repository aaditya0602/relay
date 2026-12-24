"""Relay model worker: pulls batches from the control plane, runs them and reports the results."""

import base64
import logging
import os
import random
import secrets
import signal
import socket
import threading
import time
from dataclasses import dataclass

import httpx
import psutil
import torch
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

import telemetry
from models import MODELS
from runtime import RUNTIMES, load_model

log = logging.getLogger("relay.worker")

# Short long-polls keep shutdown prompt without ever abandoning a claim the server has already answered.
CLAIM_WAIT_MS = 2000
BACKOFF_MIN_S, BACKOFF_MAX_S = 0.2, 10.0
REPORT_RETRY_S = 20.0  # fits inside a 30 s termination grace period
# /healthz fails when the main loop has not moved for this long; a running batch is allowed much longer.
STALL_S, STALL_BUSY_S = 60.0, 600.0


@dataclass
class Config:
    url: str
    token: str
    models: list
    worker_id: str
    threads: int = 1
    device: str = "cpu"
    runtime: str = "torch"
    metrics_port: int = 9100
    fault_crash_after: int = 0

    @classmethod
    def from_env(cls, env=os.environ):
        token = env.get("RELAY_WORKER_TOKEN", "")
        if not token:
            raise SystemExit("RELAY_WORKER_TOKEN is required")
        names = [n.strip() for n in env.get("RELAY_MODELS", "minilm").split(",") if n.strip()]
        unknown = [n for n in names if n not in MODELS]
        if unknown or not names:
            raise SystemExit(f"RELAY_MODELS must name models from {sorted(MODELS)}, got {names}")
        runtime = env.get("RELAY_RUNTIME") or "torch"
        device = env.get("RELAY_DEVICE") or "cpu"
        if runtime not in RUNTIMES:
            raise SystemExit(f"RELAY_RUNTIME must be one of {sorted(RUNTIMES)}, got {runtime!r}")
        if runtime != "torch" and device != "cpu":
            raise SystemExit(f"RELAY_RUNTIME={runtime} runs on cpu only, got RELAY_DEVICE={device!r}")
        return cls(
            url=env.get("RELAY_URL", "http://localhost:8080").rstrip("/"),
            token=token,
            models=names,
            worker_id=env.get("RELAY_WORKER_ID") or f"w-{socket.gethostname()}-{secrets.token_hex(3)}",
            threads=int(env.get("RELAY_THREADS") or 1),
            device=device,
            runtime=runtime,
            metrics_port=int(env.get("RELAY_METRICS_PORT") or 9100),
            fault_crash_after=int(env.get("RELAY_FAULT_CRASH_AFTER") or 0),
        )


def unknown_worker(response: httpx.Response) -> bool:
    if response.status_code != 404:
        return False
    try:
        return response.json()["error"]["code"] == "unknown_worker"
    except (ValueError, KeyError, TypeError):
        return False


def wire_result(item_id, result: dict) -> dict:
    if "vector" in result:
        raw = result["vector"].astype("<f4").tobytes()
        return {"id": item_id, "vector_b64": base64.b64encode(raw).decode("ascii")}
    return {"id": item_id, **result}


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return True
    # The CPU allocator reports exhaustion as a plain RuntimeError.
    message = str(exc).lower()
    if "failed to allocate memory" in message:  # ONNX Runtime, whose errors are not RuntimeErrors
        return True
    return isinstance(exc, RuntimeError) and ("out of memory" in message or "can't allocate" in message)


class Worker:
    def __init__(self, config: Config, models: dict | None = None):
        self.config = config
        self.models = models  # name -> object with .spec, .name and .run(inputs); loaded by run() if None
        self.stopping = False
        self.registered = False
        self.batch_id = None
        self.batches = 0
        self.heartbeat_s = 2.0
        self._progress = time.monotonic()
        self._busy = True  # loading and warm-up count as busy
        self._heartbeat_stop = threading.Event()
        headers = {"Authorization": f"Bearer {config.token}"}
        # Separate clients so a heartbeat never waits behind the long poll.
        self._client = httpx.Client(base_url=config.url, headers=headers, timeout=10, trust_env=False)
        self._heartbeat_client = httpx.Client(
            base_url=config.url, headers=headers, timeout=5, trust_env=False
        )
        self._process = psutil.Process()
        self.server = None

    # Health

    def healthy(self) -> bool:
        return time.monotonic() - self._progress < (STALL_BUSY_S if self._busy else STALL_S)

    def ready(self) -> bool:
        return self.registered and not self.stopping

    def _beat(self, busy=False):
        self._progress, self._busy = time.monotonic(), busy

    def _set_registered(self, value: bool):
        self.registered = value
        telemetry.READY.set(1 if value else 0)

    # Lifecycle

    def stop(self):
        """Finish the current batch, then leave. Only sets a flag, so it is safe in a signal handler."""
        self.stopping = True

    def _sleep(self, seconds: float, interruptible=True):
        # Sliced because a signal does not cut a single long wait short on every platform.
        end = time.monotonic() + seconds
        while not (interruptible and self.stopping) and (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.1))

    def run(self):
        self.server = telemetry.serve(self.config.metrics_port, self.healthy, self.ready)
        shutdown_tracing = lambda: None
        heartbeat = threading.Thread(target=self._heartbeat_loop, daemon=True)
        try:
            self._load_and_warm()
            shutdown_tracing = telemetry.setup_tracing(self.config.worker_id)
            self._register()
            if self.registered:
                heartbeat.start()
                self._claim_loop()
        finally:
            self._set_registered(False)
            self._heartbeat_stop.set()
            if heartbeat.is_alive():
                heartbeat.join(timeout=10)  # so no later heartbeat can follow "offline"
                self._heartbeat("offline")
            shutdown_tracing()
            self._client.close()
            self._heartbeat_client.close()
            self.server.shutdown()
            self.server.server_close()

    def _load_and_warm(self):
        if self.models is None:
            c = self.config
            self.models = {n: load_model(c.runtime, MODELS[n], c.device, c.threads) for n in c.models}
        for name, model in self.models.items():
            self._beat(busy=True)
            model.run(["warm up", "a somewhat longer warm up sentence so that padding is exercised too"])
            log.info("model %s ready", name)

    # Control plane calls

    def _register(self):
        body = {
            "worker_id": self.config.worker_id,
            "device": self.config.device,
            "runtime": next(iter(self.models.values())).name,
            "models": [
                {"name": n, "revision": m.spec.revision, "kind": m.spec.kind} for n, m in self.models.items()
            ],
        }
        delay = BACKOFF_MIN_S
        while not self.stopping:
            self._beat()
            try:
                response = self._client.post("/internal/workers/register", json=body)
                response.raise_for_status()
                self.heartbeat_s = response.json()["heartbeat_ms"] / 1000
                self._set_registered(True)
                log.info("registered as %s", self.config.worker_id)
                return
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                log.warning("register failed: %s", exc)
            self._sleep(random.uniform(delay / 2, delay))
            delay = min(delay * 2, BACKOFF_MAX_S)

    def _heartbeat(self, status: str):
        body = {
            "worker_id": self.config.worker_id,
            "status": status,
            "batch_id": self.batch_id,
            "cpu_percent": self._process.cpu_percent(None),
            "rss_bytes": self._process.memory_info().rss,
        }
        try:
            response = self._heartbeat_client.post("/internal/workers/heartbeat", json=body)
        except httpx.HTTPError as exc:
            log.warning("heartbeat failed: %s", exc)
            return
        if unknown_worker(response) and status != "offline":
            self._set_registered(False)  # the main loop registers again
        elif response.is_error:
            log.warning("heartbeat returned %s", response.status_code)

    def _heartbeat_loop(self):
        while not self._heartbeat_stop.wait(self.heartbeat_s):
            status = "draining" if self.stopping else "running" if self.batch_id else "available"
            self._heartbeat(status)

    def _claim_loop(self):
        delay = BACKOFF_MIN_S
        body = {"worker_id": self.config.worker_id, "wait_ms": CLAIM_WAIT_MS}
        while not self.stopping:
            self._beat()
            if not self.registered:
                self._register()
                continue
            started = time.monotonic()
            try:
                response = self._client.post(
                    "/internal/workers/claim", json=body, timeout=CLAIM_WAIT_MS / 1000 + 10
                )
                if unknown_worker(response):
                    self._set_registered(False)
                    continue
                if response.status_code == 204:
                    delay = BACKOFF_MIN_S
                    if time.monotonic() - started < 0.05:
                        self._sleep(0.05)  # a server that does not hold the poll must not cause a spin
                    continue
                response.raise_for_status()
                batch = response.json()
                batch_id, model, items = batch["batch_id"], batch["model"], batch["items"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                log.warning("claim failed: %s", exc)
                self._sleep(random.uniform(delay / 2, delay))
                delay = min(delay * 2, BACKOFF_MAX_S)
                continue
            delay = BACKOFF_MIN_S
            self.batch_id = batch_id
            self._beat(busy=True)
            try:
                self._process_batch(batch_id, model, items, batch.get("traceparent"))
            finally:
                self.batch_id = None

    def _process_batch(self, batch_id, model_name, items, traceparent):
        start = time.perf_counter()
        self.batches += 1
        context = TraceContextTextMapPropagator().extract({"traceparent": traceparent or ""})
        attributes = {"relay.batch_id": batch_id, "relay.model": model_name, "relay.batch_size": len(items)}
        ids = {"worker_id": self.config.worker_id, "batch_id": batch_id}
        try:
            with telemetry.tracer.start_as_current_span("execute", context=context, attributes=attributes):
                model = self.models[model_name]
                out = model.run([item.get("input") for item in items])
            results = [wire_result(item["id"], r) for item, r in zip(items, out.results, strict=True)]
        except Exception as exc:
            log.exception("batch %s failed", batch_id)
            telemetry.BATCHES.labels(model_name, "failed").inc()
            code = "out_of_memory" if is_out_of_memory(exc) else "worker_error"
            message = f"{type(exc).__name__}: {exc}"[:300]
            error = {"code": code, "message": message, "retryable": True}
            self._report("/internal/workers/fail", {**ids, "error": error})
            return

        if self.batches == self.config.fault_crash_after:
            log.error("fault injection: exiting before completing batch %s", batch_id)
            os._exit(1)

        telemetry.BATCHES.labels(model_name, "ok").inc()
        telemetry.EXECUTION.labels(model_name, "tokenize").observe(out.tokenize_ms / 1000)
        telemetry.EXECUTION.labels(model_name, "infer").observe(out.infer_ms / 1000)
        self._report(
            "/internal/workers/complete",
            {
                **ids,
                "model_revision": model.spec.revision,
                "tokenize_ms": out.tokenize_ms,
                "infer_ms": out.infer_ms,
                "total_ms": (time.perf_counter() - start) * 1000,
                "actual_tokens": out.actual_tokens,
                "padded_tokens": out.padded_tokens,
                "results": results,
            },
        )

    def _report(self, path: str, body: dict):
        """Sends complete or fail, retrying for a bounded time; the server ignores repeats."""
        deadline = time.monotonic() + REPORT_RETRY_S
        delay = BACKOFF_MIN_S
        while True:
            self._beat(busy=True)
            try:
                response = self._client.post(path, json=body)
                if unknown_worker(response):
                    log.warning("control plane forgot this worker; dropping batch %s", body["batch_id"])
                    self._set_registered(False)
                    return
                if response.status_code < 500:
                    if response.is_error:
                        log.error("%s rejected: %s %s", path, response.status_code, response.text[:300])
                    return
                problem = f"status {response.status_code}"
            except httpx.HTTPError as exc:
                problem = str(exc)
            if time.monotonic() + delay > deadline:
                log.error("giving up on %s for batch %s: %s", path, body["batch_id"], problem)
                return
            log.warning("%s failed, retrying: %s", path, problem)
            self._sleep(random.uniform(delay / 2, delay), interruptible=False)
            delay = min(delay * 2, BACKOFF_MAX_S)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config = Config.from_env()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # keep to RELAY_THREADS
    torch.set_num_threads(config.threads)
    torch.set_num_interop_threads(1)
    worker = Worker(config)
    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):  # SIGBREAK is the deliverable one on Windows
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: worker.stop())
    worker.run()


if __name__ == "__main__":
    main()
