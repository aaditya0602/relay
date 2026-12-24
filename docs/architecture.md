# Architecture

Relay serves two kinds of work on the same model workers. Interactive requests need an answer within
milliseconds to seconds. Background jobs hold up to 100,000 inputs and need to finish, not to be fast.
One control plane written in Go decides what each worker runs next; workers are Python processes that
load the models and do nothing but run batches.

```mermaid
flowchart LR
  client([Clients])
  subgraph cp [Control plane, Go]
    api[HTTP gateway<br/>keys, quotas, validation]
    sched[Scheduler<br/>policies, batching, leases]
    reg[Worker registry<br/>heartbeats]
    jobs[Job store<br/>claims, commits, reaper]
  end
  pg[(PostgreSQL<br/>jobs, items, results)]
  subgraph workers [Workers, Python]
    w1[Worker 1]
    w2[Worker n]
  end
  client -->|requests, jobs| api
  api --> sched
  api --> jobs
  sched <--> jobs
  jobs <--> pg
  reg -->|worker lost| sched
  w1 & w2 -->|claim, complete, heartbeat| api
  api --> reg
```

Prometheus scrapes the control plane and the workers, Grafana shows the metrics, and OpenTelemetry
traces go to Jaeger. None of them is needed to serve requests.

## Components

| Component | Code | Responsibility |
|---|---|---|
| Gateway | `control-plane/internal/api` | Client and worker HTTP endpoints, API keys, rate limits and quotas, input validation, error mapping |
| Scheduler | `control-plane/internal/scheduler` | Interactive queues, batch formation, policies, interactive leases, deadlines |
| Job store | `control-plane/internal/jobs` | Background jobs in PostgreSQL: claims, commits, retries, the reaper |
| Registry | `control-plane/internal/registry` | Which workers exist, what they serve, whether they are alive |
| Configuration | `control-plane/internal/config` | Defaults, YAML file, validation. Secrets come from the environment only |
| Worker | `worker/worker.py` | Claim loop, heartbeats, reporting, graceful shutdown |
| Model runtime | `worker/runtime.py` | Tokenizing, padding, execution, pooling, normalising |

The packages meet in `control-plane/internal/core`, which holds the shared types and the interfaces
between scheduler, store and gateway. The HTTP contract is in [protocol.md](protocol.md).

## The path of an interactive request

1. The gateway checks the key, the client's rate limit and quota, the model and the input, and estimates
   the number of tokens. If the queue is full the client gets a 503 with `Retry-After`.
2. The request waits in an in-memory queue. No batch exists yet.
3. A worker that has nothing to do holds an open claim. When a batch is ready, or the oldest request has
   waited `max_wait_ms`, the scheduler forms a batch for that worker and answers the claim with it.
4. The worker tokenizes, runs the model and reports the results. The gateway answers each request.

The deadline (`timeout_ms`) applies throughout. A request that can no longer be answered in time gets
a 504 straight away and does not occupy a worker.

## The path of a background job

1. The job and its items are written to PostgreSQL in one transaction, then the client gets a 202.
2. The scheduler knows how many items are claimable. When policy gives a worker to background work, the
   store marks up to a batch of items `RUNNING` with a lease and hands them out.
3. The worker's report is committed in one transaction: results, item states and job counters together.
4. The client polls the job and pages through its results.

Execution is at least once, and at most one result per item is committed.
[reliability.md](reliability.md) describes the mechanism and what happens in each kind of crash.

## Decisions

**Workers pull.** A worker asks for work when it is free. The control plane does not have to guess who
is idle, a slow worker takes less work by itself, and adding a worker needs no configuration. The cost
is one open connection per idle worker.

**Batches are formed as late as possible.** There is no queue of prepared batches. Until a worker is
free, a new request can still join the next batch and an urgent one can still overtake. This is what
allows large batches under load and a delay of at most a few milliseconds without it.

**Interactive work stays in memory, background work in the database.** A database write per interactive
request would add latency for a guarantee that the client, who is still connected, does not need: it
sees the failure and can retry. A job outlives its connection and must survive a restart.

**PostgreSQL is the queue.** Item state and results change in the same transaction, which is what makes
"at most one result" hold. A separate broker would need a protocol to keep the two in step. The price
is that throughput is bounded by the database; claims take a few milliseconds, while a batch takes
tens of milliseconds to seconds.

**Fairness is measured in tokens.** Three batches of queries and one batch of documents are not a 3:1
split of the hardware. The default policy charges each class for the padded tokens it uses.

**One control plane.** Interactive queues and the scheduler's state belong to one process, so there is
one replica, replaced rather than rolled during a deployment. Workers and jobs survive that; requests in
flight do not. Several replicas would need either a partition of clients or models between them or a
shared queue.

**Models are pinned.** Workers load exact revisions that are baked into the image and never download at
run time. Every result carries the revision that produced it.

## Failure handling

| Failure | Detection | Reaction |
|---|---|---|
| Worker crash | missing heartbeats, or lease expiry | its items are queued again for another worker |
| Worker hangs | lease stops being renewed at `max_batch_ms` | the same; a late result is discarded |
| Worker out of memory | reported by the worker | the batch is retried |
| Invalid input | reported per item | only that item fails |
| Input that crashes workers | attempts run out | its last attempt runs alone, so it fails alone (background only) |
| Control plane crash | restarted by Docker or Kubernetes | jobs continue, workers register again, interactive requests fail |
| Database down | `/readyz` fails | background work stops and resumes later. Interactive requests do not use the database, but Kubernetes stops routing to a control plane that is not ready, so there they fail too |
| Too much load | queue limits, quotas, predicted execution time | early 429, 503 or 504 instead of late answers |

## Deployment

**Docker Compose** runs PostgreSQL, the control plane and any number of workers, plus the monitoring
stack as an optional profile. Ports are bound to localhost.

**Kubernetes** manifests are in `deployments/kubernetes`: a base and two overlays that scale the workers
between two and four replicas.

| Overlay | Signal | Notes |
|---|---|---|
| `cpu-autoscaling` | average CPU use of the workers | needs only metrics-server |
| `queue-autoscaling` | queued items per worker, the longest interactive wait and the share of busy workers, from Prometheus through KEDA | reacts to work that is waiting; the busy share keeps workers that are needed although nothing waits |

CPU use cannot exceed the limit however long the queue is, so it says that workers are busy but not by
how much they are behind. The queue says so directly. Only one overlay may be active, because both
control the same replica count. A worker that is scaled down finishes its batch before it exits.

Containers run without root, without capabilities and with a read-only root filesystem.

## Security

- Client endpoints need an API key, worker endpoints a separate token; both are compared in constant
  time. The metrics endpoint is open and belongs on an internal network.
- A client can read and cancel only its own jobs. Others appear not to exist.
- Bodies, inputs, items per job and concurrent uploads are bounded.
- Traffic is plain HTTP. TLS belongs in a proxy or ingress in front of Relay.

## Limits

- One control plane replica, see above.
- No fair sharing between clients inside a queue; quotas bound what one client can occupy.
- Running batches are not preempted, so an interactive request can wait for a background batch to end.
- Measured on CPU only. The device is a setting of the worker, but no GPU was available to test it.
