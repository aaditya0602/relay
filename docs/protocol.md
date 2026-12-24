# Relay protocol

The HTTP contract between clients, the control plane and workers. All bodies are JSON.

## Client API

Requests need `Authorization: Bearer <api key>`. Every response carries `X-Request-ID`.

Errors have one shape:

```json
{"error": {"code": "queue_full", "message": "…", "request_id": "req_…"}}
```

| Status | Code | When |
|---|---|---|
| 400 | `invalid_request` | malformed JSON, unknown field, empty input, bad timeout |
| 401 | `unauthorized` | missing or wrong key |
| 404 | `unknown_model`, `not_found` | model not configured; no such job for this client |
| 409 | `job_finished`, `idempotency_conflict` | cancelling a finished job; key reused with a different body |
| 413 | `too_large` | body, input or item count over the limit |
| 422 | `inference_failed` | the model rejected the input |
| 429 | `rate_limited`, `quota_exceeded` | per-client limits; sends `Retry-After` |
| 502 | `worker_failed` | attempts exhausted because workers failed |
| 503 | `queue_full`, `shutting_down` | backpressure; sends `Retry-After` |
| 504 | `deadline_exceeded` | not finished within `timeout_ms` |

### POST /v1/inference

```json
{"model": "minilm", "input": "What is a distributed system?", "timeout_ms": 2000}
```

`timeout_ms` is optional. Response for an embedding model:

```json
{"request_id": "req_…", "model": "minilm", "model_revision": "1110a24…",
 "embedding": [0.021, -0.047], "latency_ms": 38.1, "queue_ms": 6.2, "batch_size": 8}
```

Classification models return `"label"` and `"score"` in place of `"embedding"`.

### POST /v1/jobs

```json
{"model": "minilm", "inputs": ["first document", "second document"]}
```

An optional `Idempotency-Key` header makes a retried submission return the original job.
Returns 202 with the job, or 200 when the key matched an existing job:

```json
{"job_id": "job_…", "model": "minilm", "state": "QUEUED", "total": 2, "completed": 0,
 "failed": 0, "pending": 2, "created_at": "…", "started_at": null, "finished_at": null}
```

### GET /v1/jobs/{job_id}

Returns the same job object.

### GET /v1/jobs/{job_id}/results?after=-1&limit=100

Items in input order with `index > after`. `limit` is at most 1000.

```json
{"job_id": "job_…", "state": "RUNNING", "next_after": 1, "items": [
  {"index": 0, "state": "COMPLETED", "attempts": 1, "model_revision": "…", "embedding": [0.1]},
  {"index": 1, "state": "FAILED", "attempts": 3, "error": {"code": "…", "message": "…"}}]}
```

`next_after` is null when the page reached the last item.

### POST /v1/jobs/{job_id}/cancel

Cancels items that have not finished; results of batches already running are discarded.

### Operational endpoints, without authentication

`GET /healthz` (process is up), `GET /readyz` (database reachable, not draining), `GET /metrics`.

## Worker protocol

Workers pull. Requests need `Authorization: Bearer <RELAY_WORKER_TOKEN>`.
A `404` with code `unknown_worker` from any call means the control plane has forgotten the
worker (for example after a restart): register again and carry on.

### POST /internal/workers/register

```json
{"worker_id": "w-…", "device": "cpu", "runtime": "torch",
 "models": [{"name": "minilm", "revision": "1110a24…", "kind": "embedding"}]}
```

→ `{"heartbeat_ms": 2000, "lease_ms": 10000}`. Registering an existing id replaces it.

### POST /internal/workers/heartbeat

Sent every `heartbeat_ms` from its own thread, including while a batch runs.

```json
{"worker_id": "w-…", "status": "available", "batch_id": null, "cpu_percent": 87.5, "rss_bytes": 512000000}
```

`status` is `available`, `running`, `draining` or `offline`. A heartbeat with a `batch_id` renews
that batch's lease, up to `max_batch_ms` after the claim. `offline` removes the worker and
returns anything it still holds to the queue. → `{}`

### POST /internal/workers/claim

```json
{"worker_id": "w-…", "wait_ms": 20000}
```

Long poll. → `204` when nothing was ready in time, otherwise:

```json
{"batch_id": "b-…", "model": "minilm", "class": "interactive", "lease_ms": 10000,
 "traceparent": "00-…", "items": [{"id": "req_…", "input": "text"}]}
```

### POST /internal/workers/complete

```json
{"worker_id": "w-…", "batch_id": "b-…", "model_revision": "1110a24…",
 "tokenize_ms": 1.2, "infer_ms": 20.4, "total_ms": 22.0, "actual_tokens": 210, "padded_tokens": 256,
 "results": [
   {"id": "a", "vector_b64": "…"},
   {"id": "b", "label": "POSITIVE", "score": 0.98},
   {"id": "c", "error": {"code": "invalid_input", "message": "…", "retryable": false}}]}
```

`vector_b64` is base64 of little-endian float32. → `{"accepted": 3, "stale": 0}`. Safe to retry:
repeating a completion never commits twice, the repeats are counted as `stale`.

### POST /internal/workers/fail

The whole batch failed.

```json
{"worker_id": "w-…", "batch_id": "b-…", "error": {"code": "out_of_memory", "message": "…", "retryable": true}}
```

→ `{}`

## Metrics

Control plane, on `:8080/metrics`:

| Name | Type | Labels |
|---|---|---|
| `relay_http_requests_total` | counter | `route`, `status` |
| `relay_inference_latency_seconds` | histogram | `model`, `outcome` (`ok`, `error`, `timeout`, `rejected`) |
| `relay_queue_depth` | gauge | `model`, `class` |
| `relay_queue_wait_seconds` | histogram | `model`, `class` |
| `relay_oldest_wait_seconds` | gauge | `model`, `class` |
| `relay_expired_total` | counter | `model` |
| `relay_batches_total` | counter | `model`, `class` |
| `relay_batch_size` | histogram | `model`, `class` |
| `relay_items_total` | counter | `model`, `class`, `outcome` (`ok`, `failed`, `stale`) |
| `relay_retries_total` | counter | `model`, `class`, `reason` (`lease_expired`, `worker_lost`, `error`) |
| `relay_tokens_total` | counter | `model`, `class`, `kind` (`actual`, `padding`) |
| `relay_model_execution_seconds` | histogram | `model`, `class` |
| `relay_workers` | gauge | `status` |
| `relay_worker_lost_total` | counter | |
| `relay_jobs_finished_total` | counter | `state` |

Workers, on `:9100/metrics`:

| Name | Type | Labels |
|---|---|---|
| `relay_worker_batches_total` | counter | `model`, `outcome` |
| `relay_worker_execution_seconds` | histogram | `model`, `stage` (`tokenize`, `infer`) |
| `relay_worker_ready` | gauge | |

`process_cpu_seconds_total` and `process_resident_memory_bytes` come from the client libraries.
(The Python client only exports these on Linux.)

## Traces

`POST /v1/inference` (server span) → `queue` → `batch` (one per batch, a child of the first
item's request and linked to the others) → worker `execute` → `tokenize`, `infer`.
The worker continues the `traceparent` it receives with the batch.
Tracing is on when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
