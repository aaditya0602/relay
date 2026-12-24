# Performance report

Measured on 24 December 2026 with commit `eeac48d`, autoscaling with the scaling rules of the commit after it. All tables, with the spread over the repetitions, are in
[`benchmarks/results/tables.md`](../benchmarks/results/tables.md), the raw requests next to it. How each
experiment works and what it cannot show is described in [`benchmarks/README.md`](../benchmarks/README.md).

| | |
|---|---|
| Machine | Laptop, Intel Core Ultra 7 256V (4 performance and 4 low-power cores), 16 GB, on AC power, no GPU |
| Setup | Docker VM with 8 vCPUs and 7.5 GB; one vCPU and one thread per worker |
| Model | `all-MiniLM-L6-v2`, 384-dimensional embeddings, inputs cut at 256 tokens, PyTorch unless stated |
| Texts | SciFact: 1,109 queries (short, median 22 estimated tokens), 5,183 abstracts (long, 84% at the 256 limit) |
| Load | Poisson arrivals sent on schedule whatever the server does; latency counts from the scheduled time |

Timeouts and rejections stay in every percentile, ranked behind all answered requests. A percentile that
falls on one is reported as *failed*. Values are medians of three runs, or of two for the sweeps, the
settings beside the policies, overload and the runtimes.

## Summary

- **Overload.** At twice the capacity of a worker, 32.5 requests/s are answered in time. The first version
  of the scheduler managed 2.7.
- **Scheduling.** Next to a large background job, FIFO answered no interactive request within 2 s. Sharing
  by tokens answered all of them, sharing by batches lost half.
- **Batching.** On this CPU it gives 1.4x the throughput for short texts and nothing for mixed lengths.
  Batching mixed lengths without regard to padding halves the throughput.
- **Runtime.** ONNX Runtime with int8 weights is 2.4x as fast as PyTorch on short texts and 1.9x on mixed ones,
  with the same retrieval quality.
- **Faults.** After 10 worker kills and 3 control plane kills in three jobs of 1,372 documents, no result was
  missing, duplicated or changed.
- **Scaling.** Two workers do 1.8x the work of one, four do 3.1x to 3.4x. The loss is in the laptop, not in the
  coordination.
- **Autoscaling.** When the load more than triples, scaling by queue has two more workers ready after 24 to 42 s and
  the median latency back under 200 ms after 30 to 40 s. Scaling by CPU needs 92 to 96 s and 70 to 110 s.

## Batching

One worker with 128 requests always outstanding:

| | Short texts/s | Mixed texts/s | Padding, mixed |
|---|---|---|---|
| No batching | 87.3 | 27.1 | 0% |
| Fixed batches of 32 | 107 | 14.0 | 50% |
| Dynamic, up to 32 | 103 | 14.1 | 49% |
| Dynamic, grouped by length | **128** | **28.9** | 9% |
| Dynamic, grouped by length, at most 4,096 tokens (default) | 121 | 28.6 | 8% |

![Saturated throughput, mixed lengths](../benchmarks/results/batching_mixed.png)

With one CPU thread the time of a batch grows almost in proportion to its tokens, padding included. There is
little fixed cost to share, so what batching gains on overhead it can lose on padding. Grouping by length, and
leaving a text out where its padding would cost more than sharing saves, gives twice the throughput of fixed
batches on mixed texts. It only draws level with no batching at all, though. On a GPU, where a larger batch costs
little extra, the gain should be larger; this was not measured.

At 53 short texts/s, 60% of the capacity without batching:

| | P50 ms | P95 ms | P99 ms |
|---|---|---|---|
| No batching | 20.7 | 59.5 | 84.8 |
| Fixed batches of 32 | 564 | 944 | 1,165 |
| Default | 28.9 | 71.0 | 110 |

At this load batching does not improve latency; its use is the higher capacity. Waiting up to 10 ms for company costs about 10 ms at the median. Fixed batches have to wait until 32 requests
have arrived, which takes half a second at this rate. Raising `max_wait_ms` to 100 raised P50 to 133 ms.

## Scheduling

Two workers get 125 short requests/s (half of what they can do), a burst of 100, and a job of 579 documents that
arrived before the first request. The timeout is 2 s.

| Policy | P50 ms | P95 ms | Timeouts of 1,612 | Background items/s | Job done after s |
|---|---|---|---|---|---|
| FIFO | failed | failed | 1,612 | 24.9 | 23.6 |
| Priority | 350 | 1,209 | 0 | 9.25 | 32.8 |
| Weighted by batches, 3:1 | failed | failed | 874 | 19.9 | 26.8 |
| Weighted by tokens, 3:1 (default) | 480 | 1,288 | 0 | 8.75 | 32.7 |
| Deadline | 442 | 1,401 | 0 | 9.17 | 32.9 |

![Interactive P95 latency by policy](../benchmarks/results/scheduling_p95.png)

- Under FIFO the job is older than every request and goes first.
- Counting batches treats 32 queries and 16 documents as equal although the documents take several times
  longer. The background job gets far more than a quarter of the machine, and half of the requests time out.
- Priority, weighted by tokens and deadline are close, and their ranges overlap. Interactive work needs only
  part of the capacity here, so background work gets the rest under each of them. They differ when interactive
  work alone could fill the machine: then priority and deadline starve the job, and weighted does not. That case is
  covered by tests, not by this measurement.

**Smaller background batches help.** A running batch is not interrupted, and one of 4,096 tokens takes 1.2 s.
All with weighted by tokens:

| `background_max_tokens` | P50 ms | P95 ms | Background items/s | Job done after s |
|---|---|---|---|---|
| 1,024 | 236 | 748 | 9.5 | 31.4 |
| 4,096 | 480 | 1,288 | 8.75 | 32.7 |
| 8,192 | 624 | 1,650 | 12.0 | 32.5 |

On this CPU the smaller cap lowers the P95 by 40% and costs no throughput. The default was 4,096 when these
measurements were made and has been 1,024 since. Nothing was measured again, so every other figure in this
report that involves background work is for 4,096. With 8,192, 75 requests timed out in one of the two runs. Keeping one of the two workers free
of background work gave a P95 of 1,000 ms, but the job took 44.8 s.

## Overload

One worker, mixed texts, timeout 5 s, measured capacity 29.3 texts/s. "Before" is the scheduler before it
learned to predict execution times.

| Offered load | Answered in time/s | Short texts | Long texts | Run for nothing |
|---|---|---|---|---|
| 0.5x | 12.9 | 100% | 100% | 0 |
| 1x | 28.6 | 100% | 100% | 0 |
| 2x | **32.5** | 56% | 52% | 5 of 756 |
| 2x, before | 2.7 (0–5.4) | 8% | 0% | 180 of 756 |
| 4x | **28.7** | 24% | 24% | 0.5 of 1,534 |
| 4x, before | 7.05 | 12% | 0% | 241 of 1,534 |

![Requests answered in time, by offered load](../benchmarks/results/overload.png)

The earlier version always ran the oldest requests, which at overload are the ones about to expire, and in
batches that took longer than the time they had left. The worker was busy with answers nobody was
waiting for. The current one drops a request as soon as it cannot be answered in time, and sizes batches to
the deadlines of their members. [scheduling.md](scheduling.md#deadlines-and-overload) describes the rules.

Two short runs per load leave a wide spread, 28 to 37 answers/s at 2x, so the 111% of the capacity reached there
is not a real gain. At 1x every request is answered, with a median latency of 450 ms.

## Scaling

A background job larger than the measured window:

| Workers | Documents/s | Speedup | Queries/s | Speedup | Speed of a busy worker, documents |
|---|---|---|---|---|---|
| 1 | 13.3 | 1.00x | 119 | 1.00x | 100% |
| 2 | 24.3 | 1.82x | 214 | 1.79x | 100% |
| 4 | 45.8 | 3.44x | 366 | 3.07x | 91% |

Workers spend 94% to 100% of their time computing at every count, so claiming and reporting are not the limit.
What falls is the speed of each worker while it computes, for queries to 73% with four workers: they cannot all
have a performance core, and they share memory bandwidth and the power budget of a laptop. The factors are
uncertain by more than the spread suggests, since they rest on the speed of the single worker. In an earlier
session that was 15.7 documents/s, and four workers came out at 2.6x. How Relay scales over separate machines was
not measured.

(The table in `results` shows up to 104% for time spent computing. Throughput and execution time are measured
over slightly different windows, which leaves an error of a few percent.)

## Fault injection

Jobs of 1,372 documents on two workers. Processes are killed with SIGKILL while they hold work. SQL checks
the outcome, and a trigger records every write to the results table.

| | Undisturbed | Worker kills | Worker kills, repeated | Control plane kills |
|---|---|---|---|---|
| Kills | 0 | 5 | 5 | 3 |
| Missing results | 0 | 0 | 0 | 0 |
| Duplicate results | 0 | 0 | 0 | 0 |
| Results changed after commit | 0 | 0 | 0 | 0 |
| Items run twice | 0 | 82 | 82 | 0 |
| Job duration s | 52.7 | 66.9 | 62.4 | 63.5 |

- **Worker kills.** All 164 items held by the ten killed workers were run again by another worker. They were
  reassigned 4.5 to 7.9 s after the kill, which is mostly the 6 s of silence after which a worker counts as
  lost.
- **Control plane kills.** It was started again after 2 s and was ready 0.3 s later. The workers kept
  computing meanwhile, and all 101 items in flight were committed without being run again.
- The embeddings equal those of the undisturbed run, with a largest difference of 8e-8 in one component.

Items can run more than once; at most one result is committed. Thirteen kills test that claim and do not
prove it. [reliability.md](reliability.md) gives the argument.

## Runtimes

One worker, the same vCPU for each runtime:

| | PyTorch | ONNX | ONNX int8 |
|---|---|---|---|
| Short texts/s, saturated | 125 | 131 | **305** |
| Mixed texts/s, saturated | 26.4 | 23.6 | **49.5** |
| P50 / P95 ms at 68 short texts/s | 32.2 / 77.6 | 27.8 / 57.3 | 17.5 / 26.3 |
| nDCG@10 on SciFact, 300 queries | 0.6451 | 0.6451 | 0.6488 |
| Recall@10 | 0.7833 | 0.7833 | 0.7827 |
| Mean cosine to PyTorch | – | 1.000 | 0.993 |

Float32 ONNX is as fast as PyTorch within the noise. int8 is much faster and finds the documents equally well;
the small advantage in nDCG is not meaningful. Its embeddings are not interchangeable with float32 ones, and they
depend slightly on the batch (up to 0.03 in one component), because activations are scaled per batch. PyTorch is
therefore the default. Accuracy comes from `worker/evaluate_runtimes.py`.

## Correctness of batching

`tests/correctness` compares padded batches of 8, 32 and 64 with one text at a time. For PyTorch the largest
difference was 2.1e-7 in an embedding component and 3.2e-6 in a classification score, with identical labels. The
embeddings match `sentence-transformers` to 1.2e-7. CI repeats these tests on every push.

## Autoscaling

On a Kind cluster with two to four workers. The load is 15 mixed texts/s for a minute, then 50 or 55 for three
minutes, then 15 again. Requests time out after 5 s. Both autoscalers aim at 70% busy workers; the one based on the
queue also reacts to waiting work. One run each.

| | 50/s, queue | 50/s, CPU | 55/s, queue | 55/s, CPU |
|---|---|---|---|---|
| Decision to scale up after s | 20.0 | 43.4 | 17.5 | 41.5 |
| First new worker ready after s | 26.5 | 50.0 | 24.1 | 48.0 |
| All four ready after s | 41.6 | 95.6 | 24.1 | 91.7 |
| Median latency under 200 ms again after s | 40 | 70 | 30 | 110 |
| High load: answered | 100% | 99.4% | 99.8% | 96.2% |
| High load: answered within 500 ms | **82%** | 67% | **84%** | 42% |
| Back to two workers, s after the load fell | 156 | 164 | 170 | 176 |

![Latency and ready workers](../benchmarks/results/autoscaling.png)

- **New workers** are ready about 7 s after the decision. The images are already on the node, so this is the time to
  start Python and load the model. The rest of the delay is the signal: waiting work shows at once, average CPU use
  only after the metrics pipeline has caught up.
- **Queue wait falls** once the workers are there. The median went from a peak of 1.9 to 4.2 s to about 0.1 s. How
  long that takes depends on the backlog built up before, which is why the slower autoscaler pays twice.
- **Interactive latency** is not acceptable during the first half minute or more. A limit of 500 ms through such a
  jump needs spare workers, not a faster autoscaler.
- **Idle workers** leave one by one after a deliberate wait of two minutes, and no request failed because of it.

Two faults showed up only here and were fixed before these runs. Batches formed from a short queue mixed long and
short texts, so a backlog never cleared even with four workers. And with the queue as the only signal, workers were
removed in the middle of the high load, because nothing waits while there are enough of them.

## Limits of these measurements

- Everything runs on one laptop: load generator, control plane, PostgreSQL and workers. There is no network
  between them.
- Two or three repetitions show gross noise and do not support confidence intervals. Differences of 10% or
  less should not be read as real.
- The cores are not equal, and the VM cannot tell which one it gets.
- One embedding model on CPU. Nothing here says how Relay performs on a GPU.
- The laptop has to be in its performance mode. In a quieter mode the same benchmarks ran about a third slower.
- The load generator adds about 1 ms at the median and 2 ms at P99, measured against a server that answers at
  once.
