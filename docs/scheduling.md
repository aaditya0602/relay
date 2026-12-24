# Scheduling

The scheduler decides what each worker runs next. It lives in
`control-plane/internal/scheduler`: `policy.go` holds the decisions as functions of their
arguments, `estimate.go` the prediction of execution times, `scheduler.go` the queues, leases and
wake-ups around them.

## Late binding

There is no queue of prepared batches. Interactive items wait in one bounded in-memory queue per
model, background items stay in Postgres, and a batch is formed at the moment a worker claims.
Until then nothing is committed: an item that arrives while all workers are busy can still join
the next batch, and a more urgent one can still go before it.

A worker long-polls in `Claim`. If nothing is ready it is parked. Parked workers are kept in
arrival order, and every event that can create work (a submission, a change in the background
backlog, a finished or lost batch, a timer) offers the available work to them one at a time under
one lock, so a batch goes to exactly one worker. The timer is set to the earliest instant at which
something is due: a partial batch becoming ready, a deadline, a lease expiry, the end of a pause.
Nothing polls.

A worker that serves several models chooses among all of their flows. A *flow* is one model and
one class, for example interactive `minilm`.

## When a batch is ready

An interactive batch is dispatched when the first of these holds:

- a full batch is waiting: `max_batch_size` items, or fewer if that many rows of the longest
  waiting length would exceed `max_batch_tokens`;
- the oldest item has waited `max_wait_ms`;
- the earliest deadline is closer than the predicted execution time (next section), increased by
  the usual prediction error, plus `deadline_margin_ms`.

Background work is ready whenever there is any. Its batches are limited by
`background_max_batch_size` and `background_max_tokens`.

If a deadline passes while the item is running, the caller is told at once and the result is
discarded as stale when it arrives.

## Execution time

The scheduler learns how long batches take from the time between claim and completion, which
includes the round trip. Per model and worker it fits

    seconds = fixed + per_token * (rows * longest row, in estimated tokens)

by least squares on the relative error. Both classes contribute, since they run on the same
hardware. A worker without a history uses the fit over all workers of the model. Until the first
batch has completed nothing is predicted, and nothing is held back or dropped because of it.

- **Changes of speed.** Past batches fade by 15% with each new one. After a batch that took more
  than twice or less than half its prediction they fade much faster. One batch counts as at most
  four times its prediction, so a single stall does not dominate.
- **Error.** The fit also tracks its typical error. Decisions about deadlines allow for that error
  and for `deadline_margin_ms`.
- **Unknown shape.** If all batches so far had similar sizes, the data cannot tell a fixed cost
  from a cost per token. The prediction is then the lowest that the data allow, for larger and for
  smaller batches. Trying another size corrects a hopeful estimate. A pessimistic one would
  prevent the attempt and never be corrected.

## Deadlines and overload

Work that finishes after its deadline is wasted. If batches are formed without regard to that, a
sustained overload leaves the oldest items waiting until just before their deadlines, workers
then spend all their time on items that expire while running, and hardly anything is answered.
The following rules apply under every policy.

**Size.** `max_batch_tokens` caps rows times longest row of an interactive batch, 0 means no cap.
A batch also stops growing when its predicted time would exceed what any of its members has left.
The default of 4096 suits CPU workers, where a larger batch takes proportionally longer and gains
nothing. On hardware where most of the time is fixed, raise it or set it to 0: in the simulated GPU
below the default costs about a third of the capacity.

**Hopeless items.** An item is answered with a deadline error and counted in
`relay_expired_total` when its deadline has passed, or when even the fastest worker would miss it
running the item alone. A slower worker skips items that only a faster one can still finish.

**Overload.** The item that the policy puts first normally goes. Always sizing the batch to its
deadline is a trap, though. Where the fixed cost dominates, a nearly late item dictates a batch of
one or two, the queue grows meanwhile, the next item is nearly late as well, and it stays that way.
So the first item is passed over when both of these hold:

1. The batch it allows is too small to be worthwhile: its rows take noticeably longer than they
   would as part of a full batch of the same length (efficiency below 0.9).
2. Running it would make an item behind it late, even if the rest were served in ideal batches.

The batch is then formed from items with more slack. The first threshold tried is the time of a
full batch of the longest waiting length, which puts long texts at no disadvantage. If that yields
too little, eight lower and higher thresholds taken from the queue are tried, and the lowest whose
efficiency is within 10% of the best is used. Padding does not count against a batch here. Long
texts are mostly cut to the same length and need none, so a measure that includes padding prefers
them every time and starves the short ones. Items passed over stay in the queue, and are served
if the pressure ends in time. Without overload the second condition fails and nobody is passed
over.

**Correcting a wrong prediction.** If every waiting item looks hopeless to a worker, it still runs
the one closest to making it from time to time: after a pause of four times the predicted time,
at least one second and at most ten. If the prediction was wrong, the result corrects it.

### Simulation

`overload_test.go` runs the scheduler on a simulated clock against two workers, with Poisson arrivals
and execution times with a spread of about 20%. The lengths follow the SciFact texts of the
benchmarks: half are queries with a median of 22 tokens, half are documents, of which 84% are cut to the
limit of 256. Two kinds of hardware are modelled:

| | Fixed | Per token | Timeout | Token cap | Capacity |
|---|---|---|---|---|---|
| CPU | 20 ms | 1.6 ms | 5 s | 4096 | 9.0 items/s |
| GPU | 800 ms | 0.02 ms | 2 s | none | 68 items/s |

Capacity is the rate at which a long queue without deadlines is cleared. The table gives goodput, the
rate of answers in time, divided by capacity, and the share of short and long texts answered. The
policy is `weighted`, each value is a mean over six seeds of 90 s, after 15 s at low load. "Before" is
the scheduler without the rules above, without a token cap and without weighing padding (see
[length-aware batching](#length-aware-batching)), relative to its own capacity of 6.4 items/s on the
CPU and 71 on the GPU.

| Load | CPU before | CPU now | short / long | GPU before | GPU now | short / long |
|---|---|---|---|---|---|---|
| 0.5 | 0.50 | 0.50 | 100% / 100% | 0.50 | 0.49 | 97% / 98% |
| 0.9 | 0.27 | 0.89 | 100% / 99% | 0.78 | 0.84 | 94% / 92% |
| 1.2 | 0.09 | 1.01 | 89% / 81% | 0.24 | 0.94 | 80% / 76% |
| 2 | 0.15 | 1.20 | 75% / 45% | 0.05 | 0.94 | 47% / 46% |
| 4 | 0.19 | 1.79 | 70% / 20% | 0.02 | 0.95 | 25% / 23% |

Goodput above 1 on the CPU does not mean more tokens per second. Capacity is measured on the full
mix, while under overload more of the long texts are given up, and the short ones that are answered
instead cost less.

Never passing over the first item was measured in the same way. On the GPU goodput then falls to 0.68,
0.59 and 0.46 at loads 1.2, 2 and 4. On the CPU, where small batches cost little, it is higher: 1.05,
1.37 and 2.20, at the expense of long texts, of which 13% are answered at load 4.

The tests assert goodput of at least 80% of the smaller of load and capacity for all policies, that
neither short nor long texts are starved, recovery within seconds after an overload, and recovery from token
estimates that are off by a factor of two and from workers that become 3 or 20 times slower for a
while. These are simulations with an idealised cost model, not measurements of a deployment.

## Policies

Set by `scheduler.policy`. Flows are considered in the order below and the first that may run is
served.

| Policy | Order |
|---|---|
| `fifo` | Oldest item first, across classes. A background item is as old as its job. |
| `priority` | Interactive before background; oldest item first within a class. |
| `weighted` | Smallest virtual start time first (next section); ties go to interactive. |
| `deadline` | Interactive by earliest deadline, then background if there is slack. |

Two rules apply to interactive batches that are still forming:

- They never hold back another interactive flow that is ready.
- They hold back background work that comes after them in the order. The worker idles for at most
  `max_wait_ms`; a background batch started in that gap would delay the interactive one by its
  whole execution time.

The `deadline` policy replaces the second rule with a slack test. While interactive items are
waiting, background may take the worker only if

    now + predicted background time + margin <= earliest deadline - predicted interactive time

Both predictions include the usual error. The size of the next background batch is taken to be that
of the previous one.

An interactive batch that is ready still goes first, even with plenty of slack. Otherwise every
request would be delayed until its slack ran out.

`priority` and `deadline` starve background work for as long as interactive batches are always
ready. `fifo` lets one large job delay every later request. `weighted` does neither, and is the
default.

## Fairness accounting

`weighted` is start-time fair queueing. Each flow has a finish tag, the virtual time at which the
work charged to it ends. The flow with the smallest tag is served, virtual time advances to that
tag, and the tag grows by `cost / weight`.

**Cost.** With `cost_unit: batches` every batch costs 1, so weights 3 and 1 mean three interactive
batches for each background batch while both have work, whatever their sizes. With
`cost_unit: tokens` a batch costs its rows times its longest row, which is what the model computes
over. The cost is estimated at dispatch and replaced by the reported `padded_tokens` on completion,
so a systematic error in the estimates does not shift the shares. The size of a background batch is
not known until the store has claimed it; until then the flow is charged for its previous one.
A batch that fails or is lost keeps its estimated cost, since the worker probably spent the time.

**Several models.** The weights belong to the classes. The weight of a class is divided equally
among the flows of that class that competed for the worker, so two busy interactive models share
the interactive weight instead of doubling it.

**Idle flows.** A flow that did not compete when a batch was dispatched has its tag raised to the
current virtual time when it next competes. It cannot save up credit and then monopolise the
workers. "Did not compete" covers an empty flow, one held by the reserved worker cap or a pause
after a store error, and one whose model the claiming worker does not serve. Raising the tag also
closes the books on earlier batches: a late correction to one of them is ignored.

Shares hold only while both classes have work and the cap below is not in force. Fairness is
between flows, not between clients.

## Length-aware batching

Rows are padded to the longest in the batch, so mixing short and long inputs wastes compute. With
`batching.length_aware` the batch starts with the item the policy says goes next (the oldest, or
the earliest deadline under `deadline`) and is filled with the waiting items closest to it in
estimated tokens. With it off, batches are filled in strict queue order.

Filling by length alone would let an item of unusual length be passed over by newer items
until it became the oldest. Giving precedence to items that have waited longer than
`max_wait_ms` does not solve this: under load everything has waited that long, and the rule turns
back into strict order. Reordering is therefore confined to a *window*:

1. A window opens on the oldest `4 * max_batch_size` waiting items. Later arrivals are not
   considered until the next window, however well they fit.
2. When fewer than `max_batch_size` items of a window are left, the next one opens. The leftover
   items all go in the next batch, which is filled up from the new window.
3. Inside a window, items that could not wait for one more batch (less time left, after the
   allowances, than two full batches are predicted to take) are preferred. If there are more of
   them than places, length decides between them, so grouping survives even when everything is
   urgent.

**Padding against sharing.** With few items waiting, the closest in length can still be far away.
An item joins a batch only if that adds at most 1.25 times what running it alone is predicted to
take. Where time goes with the tokens, a query does not join a batch of documents, since it would be
padded to their length. Where most of the time is fixed, everything may join. The same rule covers
both, because it uses the learned [execution time](#execution-time); until something has been learned
it excludes nothing.

Without it a backlog can sustain itself. The shorter the queue, the fewer texts of similar length it
offers, the more padding is computed, and the slower the queue gets shorter. On four CPU workers the
median wait stayed above 3 s at loads that they could have cleared. `TestBacklogClears` covers this.

Items that do not fit the token cap or the deadlines of the batch, or that do not pay, are skipped, and the next closest
in length is tried. This does not apply to leftovers: if one does not fit, the batch is closed
without opening the next window.

**Bound.** With B = `max_batch_size`, a window holds at most 4B items, and no later arrival is
served before the window is down to leftovers. An item is therefore overtaken by at most 4B − 1
items that arrived after it. `TestFormWaitingBound` checks this on random queues. When only
`max_batch_size` limits the batches, it amounts to at most four batches more than in strict
order. The bound does not cover items passed over during overload.

Items returned for a retry go to the front and count as items ahead. Under the `deadline` policy
the queue is ordered by deadline, so items that arrive later with earlier deadlines count too.

The gain depends on the mix of lengths and on the queue depth: with no more than one batch waiting
there is nothing to choose from. In `TestLengthAwareReducesPadding` (synthetic lengths with a long
tail, batches of 32, 128 items always waiting) padding falls from 73% to 51% of the computed tokens.
That measures batch composition only, not throughput.

Background batches are grouped by the store, which receives the same setting with each claim.

## Non-preemption

A running batch is never interrupted. Consequences:

- An interactive item that arrives just after every worker has started background work waits for
  one of them to finish, under every policy. That wait is bounded by the background batch time, so
  `background_max_tokens` is the setting that limits it. The default of 1024 suits CPU workers, where
  smaller batches cost no throughput: against 4096 it lowered the interactive P95 from 1,288 to 748 ms
  in the [measurement](performance_report.md#scheduling). Raise it on hardware where most of the
  time of a batch is fixed. There many small background batches use up the workers: in the simulated
  GPU above, at twice the capacity under `weighted`, 1024 instead of 4096 lowers the interactive
  goodput from 0.61 to 0.36.
- `reserved_workers` limits background work to `max(1, live workers - reserved_workers)`
  concurrent batches per model. The minimum of one means that a model with a single worker has no
  reserved capacity.
- The slack test relies on a prediction. A background batch that is slower than the usual error
  allows for can still make an interactive item late.

## Leases and retries

A claimed batch is leased for `lease_ms`. Heartbeats extend the lease until `max_batch_ms` after
the claim. Interactive leases are kept in memory, background leases in the store.

When a lease expires, the worker is lost, or the batch or an item fails with a retryable error,
interactive items go back to the front of the queue in their original order. After
`interactive_tries` dispatches the caller gets the error instead. An item missing from a report
counts as a retryable failure; unknown ids and duplicates in a report are ignored. A completion for
a batch that has been reassigned, or was already completed, is counted as stale. Each caller
gets one outcome.

A batch the scheduler does not know is passed to the store, because background batches outlive a
restart of the control plane. Interactive items do not: their callers are connected to the process
that queued them.

If the store fails or is slow to answer a claim (two seconds), background work for that model pauses for
half a second, doubling up to ten. Workers serve interactive work in the meantime.

## Limits

- `max_queue_size` caps waiting interactive items per model and the client's `max_queued` quota
  caps them per client. Running items do not count.
- There is no fair sharing between clients inside a queue. A round robin over clients would compete
  with grouping by length for the same places in a batch, and would need its own waiting bound. The
  quota limits how far one client can push back the others.
- Items that fail together are retried together, so one input that crashes a worker can use up the
  attempts of the others in its batch.
- All queues belong to one process. Two control planes would each schedule only their own
  interactive items.
- After a restart, background batches that were already running are not counted against the reserved
  worker cap, and their tokens and execution time are not recorded.
- A batch whose lease expires is not measured. A worker that hangs on every batch is dealt with by
  leases and health checks, not by the execution time estimate.
- Execution time estimates are kept in memory and relearned after a restart. Until the first batch
  completes, batches are limited only by `max_batch_size` and `max_batch_tokens`.
- Predictions depend on the token estimates made at admission. A constant error is absorbed by the
  fit, an error that varies between texts shows up as a larger allowance.
