# Relay

[![ci](https://github.com/aaditya0602/relay/actions/workflows/ci.yml/badge.svg)](https://github.com/aaditya0602/relay/actions/workflows/ci.yml)

Relay serves text models to two kinds of clients at once: interactive requests that need an answer now, and
background jobs of up to 100,000 inputs that need to finish. A control plane in Go batches and schedules the
work across Python workers, which run the models on PyTorch or ONNX Runtime.

```mermaid
flowchart LR
  c([Clients]) --> cp[Control plane, Go<br/>gateway, scheduler, job store]
  cp <--> pg[(PostgreSQL)]
  w[Workers, Python<br/>MiniLM, SST-2] -->|claim, complete, heartbeat| cp
  cp & w -.-> o[Prometheus, Grafana, Jaeger]
```

## What it does

- **Dynamic batching at the last moment.** A batch is formed when a worker asks for one, from whatever is
  waiting then, grouped by length to cut padding.
- **Four scheduling policies.** FIFO, strict priority, weighted fair sharing by tokens (the default) and
  deadline-aware.
- **Overload handling.** The scheduler learns how long batches take, does not start work that cannot finish in
  time, and pushes back with quotas and bounded queues.
- **Durable jobs.** Leases, heartbeats, retries with backoff, idempotent submission and recovery after a crash
  of any process. Items may run more than once; at most one result per item is committed.
- **Autoscaling on Kubernetes**, by queue (KEDA) or by CPU.
- **Observability.** Metrics, a Grafana dashboard, alerts, and one trace from the HTTP request to the model.

## Results

Measured on a laptop without a GPU, with everything on the same machine. The
[performance report](docs/performance_report.md) has the method, the spread and the limits.

| | |
|---|---|
| Overload, twice the capacity of a worker | 32.5 requests/s answered in time; 2.7 with the first version of the scheduler |
| Interactive requests next to a large background job | none of 1,612 timed out with fair sharing by tokens; all did with FIFO |
| Batching texts of mixed length | 2.0x the throughput of fixed batches, level with no batching |
| Batching short texts | 1.4x the throughput without batching |
| ONNX int8 instead of PyTorch | 2.4x the throughput on short texts, same retrieval quality |
| 10 worker kills and 3 control plane kills | no result missing, duplicated or changed |
| Autoscaling when the load more than triples | latency recovers in 30 to 40 s by queue, 70 to 110 s by CPU |

![Latency and ready workers while the load rises and falls](benchmarks/results/autoscaling.png)

The Grafana dashboard while two workers serve 45 interactive requests/s and two jobs of 900 documents:

![Grafana dashboard under mixed load](docs/dashboard.png)

## Quick start

Needs Docker with Compose and about 5 GB of disk for the images.

```sh
cp .env.example .env          # change the values before exposing Relay to a network
docker compose up -d --build --scale worker=2
```

The first build downloads PyTorch and the models. Then:

```sh
curl -s localhost:8080/v1/inference -H "Authorization: Bearer dev-key-change-me" \
  -d '{"model": "sst2", "input": "I loved every minute of it."}'

curl -s localhost:8080/v1/jobs -H "Authorization: Bearer dev-key-change-me" \
  -d '{"model": "minilm", "inputs": ["first document", "second document"]}'
curl -s localhost:8080/v1/jobs/<job_id>/results -H "Authorization: Bearer dev-key-change-me"
```

Add `--profile monitoring` for Grafana on <http://localhost:3000> and Prometheus on <http://localhost:9090>.
With `make up`, traces go to Jaeger on <http://localhost:16686> as well. Ports can be changed in `.env`.

On Kubernetes, with [kind](https://kind.sigs.k8s.io) and kubectl:

```sh
make kind-up SCALING=queue-autoscaling     # or cpu-autoscaling, or base
```

## Settings

[`control-plane/config.example.yaml`](control-plane/config.example.yaml) lists every setting of the control
plane with its default. Workers are configured by environment variables:

| Variable | Default | |
|---|---|---|
| `RELAY_MODELS` | set by Compose to `minilm,sst2` | models this worker loads |
| `RELAY_RUNTIME` | `torch` | `torch`, `onnx` or `onnx-int8` |
| `RELAY_THREADS` | `1` | CPU threads per worker |

## Tests

```sh
make test          # Go unit tests, worker tests, batching correctness against single runs
make integration   # against the running stack
make lint
```

The store tests need a PostgreSQL in `RELAY_TEST_DATABASE_URL` and are skipped without it. CI runs all of them,
the Go tests with the race detector, and starts the whole stack from scratch.

## Documentation

- [Architecture](docs/architecture.md): components, request paths, decisions and their costs
- [Scheduling](docs/scheduling.md): policies, batching, fairness, overload
- [Reliability](docs/reliability.md): leases, commits, what each crash does
- [Protocol](docs/protocol.md): HTTP API, worker protocol, metrics
- [Performance report](docs/performance_report.md): results and what they do not show
- [Benchmarks](benchmarks/README.md): how to run them, method and limits

## Limits

Relay runs one control plane replica, serves plain HTTP and has been measured on CPU only. The
[architecture document](docs/architecture.md#limits) has the details.
