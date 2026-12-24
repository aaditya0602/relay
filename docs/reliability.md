# Reliability of background jobs

Background jobs live in PostgreSQL and survive a crash of any Relay process. Interactive requests
live in the memory of the control plane and do not. This document describes the first kind in
detail; the code is in `control-plane/internal/jobs`.

## The guarantee

**An item may be executed more than once. At most one result per item is ever committed.**

A worker that runs a batch and dies before reporting has done work that nobody will see, and
another worker does it again. Relay does not try to prevent that. What it prevents is a second
result being stored, a counter being incremented twice, or a late result replacing a newer one.

As long as the database and at least one worker for the model come back eventually, every item
reaches a final state.

## Life cycle

```
item   QUEUED ──claim──▶ RUNNING ──result──────────────▶ COMPLETED
         ▲                  │ ├────permanent error, or
         │                  │ │    no attempts left─────▶ FAILED
         └──retryable error─┘ │
            or lost lease     └────job cancelled───────▶ CANCELLED   (also from QUEUED)

job    QUEUED ──first claim──▶ RUNNING ──last item done──▶ COMPLETED  (at least one item succeeded)
         │                        │                    └──▶ FAILED     (every item failed)
         └────────────────────────┴──cancel───────────────▶ CANCELLED
```

Submitting a job inserts the job and all its items in one transaction, so a job is either entirely
there or not at all. The response is sent after the commit.

An `Idempotency-Key` is unique per client. The job row stores a hash of the model and inputs:
repeating the key with the same body returns the first job, with a different body it is a conflict.
Submissions of one client run one at a time, under an advisory lock. This also makes the limit on
unfinished items (`max_active_items`) exact when submissions race.

## Leases

Claiming a batch marks its items `RUNNING` and stores the batch id, the worker id, the claim time and
the lease expiry in each item row, and counts an attempt. Heartbeats that name the batch extend the
lease, but never beyond `max_batch_ms` after the claim, so a worker that hangs while its heartbeat
thread lives on still loses the batch.

A lease ends in one of these ways:

| Event | Effect on the item |
|---|---|
| result reported | `COMPLETED` |
| permanent error reported | `FAILED` |
| retryable error reported, or item missing from the report | queued again after a backoff |
| worker declared lost, or it left | queued again at once, reason `worker_lost` |
| lease expired, found by the reaper every `reap_interval_ms` | queued again at once, reason `lease_expired` |
| job cancelled | `CANCELLED` |

Every claim counts as an attempt, whatever happens to it. When attempt number `max_attempts` ends
without a result the item is `FAILED`, and the last error is stored as its outcome (`worker_lost`
and `lease_expired` for lost leases). The backoff is `retry_backoff_ms`, doubled for each further
attempt.

**One bad input must not take others with it.** If an input crashes the worker, everything in its
batch loses an attempt. An item on its last attempt is therefore always dispatched alone. The bad
input then fails by itself and its former neighbours succeed by themselves.

## Committing a report

A report is processed in one transaction:

1. Lock the items that are still `RUNNING` under this batch id and this worker id. If another
   transaction holds one of them, PostgreSQL waits and then checks the condition again.
2. Move each of them to its next state, insert the results, and add to the job counters. The update
   that brings the counters to the total also sets the final job state.
3. Commit, then answer the worker.

Results for items that step 1 did not return are counted as stale and dropped. This covers a repeated
report, a report after the item was given to someone else, and a report for a cancelled job. The
worker may repeat a report as often as it likes. As a second line of defence, the primary key of
`results` allows one row per item.

A lease that has expired but has not been reaped is still good: the work is done, and discarding it
would only cause it to be done again.

## What happens in a crash

| Failure | Consequence |
|---|---|
| Worker process dies | Its items return to the queue when the missing heartbeats are noticed (`offline_after_ms`) or the lease expires. One attempt is used up. |
| Worker hangs | The lease stops being renewed at `max_batch_ms`. If the worker finishes after that and the item has been queued again, its result is stale. |
| Response to a claim is lost | The items stay leased to a batch nobody runs, until the lease expires. One attempt is used up. |
| Response to a report is lost | The worker repeats the report; the results are already stored and count as stale. |
| Control plane dies | Jobs, leases and results are in the database. See below. |
| Control plane dies during a transaction | PostgreSQL rolls it back. The worker repeats its report, or the client its submission. |
| PostgreSQL restarts | Requests that need it fail meanwhile. Committed transactions are kept, provided `fsync` and `synchronous_commit` are on, which is the default. |

**Restart of the control plane.** Nobody can renew leases while it is down, so an expired lease does
not mean that the worker is gone. On start, every running item gets a fresh lease of `lease_ms`. A
worker that finishes after the restart commits normally; the items of a worker that is gone are
reaped once that lease expires.

**What is lost.** Interactive requests that are queued or running when the control plane dies are
lost: their connections break, and the clients have to send them again. The same goes for a job
submission that was not yet answered, except that it may have been committed. Clients that send an
`Idempotency-Key` can repeat it safely.

## The backlog counter

The scheduler asks for the number of claimable items and the age of the oldest on every decision, so
both are kept in memory. If the counter were stuck at zero while items were waiting, they would
never run. It is kept right as follows:

- *Claimable* is a stored property (`QUEUED` and no `next_attempt_at`) and does not depend on the
  clock. A retry in backoff is not claimable until a transaction clears `next_attempt_at`. A timer
  triggers that when the backoff ends, and the reaper repeats it on every pass, which covers timers
  lost in a restart. The change is signalled to the scheduler like any other growth.
- Each transaction applies its change to the counter after it commits. The changes are sums per job,
  so the order in which concurrent transactions apply them does not matter.
- The counter is rebuilt from the database at start, every 10 seconds, and on the next reaper pass
  after a commit whose outcome is unknown. The rebuild pauses commits only while it takes a snapshot;
  changes made during the count are recorded and added to it.

An error in the other direction, a counter above zero with nothing to claim, costs an empty claim.

## Locking

Every transaction locks item rows first, in the order of job and index, and job rows after that, in
submission order. Claims and the reaper skip locked items. If PostgreSQL still reports a deadlock or
a serialization failure, the transaction is repeated, up to 6 times in total.

Claims for one model run one at a time within the control plane, so that two of them do not choose the
same items. `SKIP LOCKED` and a check of the state keep claims correct even if two control planes
overlap during a deployment, though the backlog of each then lags behind the other's changes by up
to 10 seconds.

## Measurements

From the benchmarks in `control-plane/internal/jobs/bench_test.go`: PostgreSQL 17.6 in a container on
a laptop (Core Ultra 7 256V, other work running), client in the same network namespace, **`fsync`
off**. With `fsync` on, every commit also waits for the disk, which these numbers leave out.

| Operation | Time |
|---|---|
| Submit a job of 100,000 short inputs | 0.54 s |
| Cancel a job of 100,000 queued items | 1.1 s |

Batches of 32 with length-aware claims and 384-dimensional results, 100,000 items queued, 1,000 batches:

| | Claim p50 | Claim p99 | Commit p50 | Commit p99 |
|---|---|---|---|---|
| no finished items in the table | 1.3 ms | 4.5 ms | 1.9 ms | 14.2 ms |
| 300,000 finished items in the table | 2.4 ms | 5.9 ms | 3.0 ms | 23.1 ms |

A claim reads up to 512 candidates from a partial index that contains only claimable items, so
finished items are not scanned. Index entries of items finished since the last vacuum are the
exception: the first claim after 300,000 items had been finished in one statement took 33 ms.
