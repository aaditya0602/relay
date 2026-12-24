# Scheduling

The scheduler decides what each worker runs next. It lives in
`control-plane/internal/scheduler`: `policy.go` holds the decisions as functions of their
arguments, `scheduler.go` the queues, leases and wake-ups around them.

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

- `max_batch_size` items are waiting;
- the oldest item has waited `max_wait_ms`;
- the earliest deadline is closer than the expected execution time plus `deadline_margin_ms`.

The expected execution time is a moving average, per flow, of the time from claim to completion
(each batch contributes a fifth). It is zero until the first batch has completed.

Background work is ready whenever there is any. Its batches are limited by
`background_max_batch_size` and `background_max_tokens`.

Items whose deadline has passed are removed before every decision, under every policy. They count
in `relay_expired_total` and use no compute. If the deadline passes while the item is running, the
caller is told at once and the result is discarded as stale when it arrives.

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

    now + expected background time + margin <= earliest deadline - expected interactive time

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
3. Inside a window, items that could not wait for one more batch (deadline closer than twice the
   expected execution time plus the margin) are preferred. If there are more of them than places,
   length decides between them, so grouping survives even when everything is urgent.

**Bound.** Let B be the batch size and k the number of items ahead of an item when it arrives. In
strict order it leaves with batch ⌊k/B⌋ + 1, counting from its arrival. Every batch dispatched before
the item's window opens takes B items that were ahead of it, so the batch that opens its window is
at most number ⌊k/B⌋ + 1. That batch takes the r < B leftovers and B − r items of the window. The
window holds at most 4B items including the leftovers, so three more batches leave no more than r
of them, and those go in the batch after that. The item leaves with batch ⌊k/B⌋ + 5 at the latest,
at most four batches of its flow later than in strict order. `TestFormWaitingBound` checks this on
random queues.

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
  `background_max_tokens` is the setting that limits it.
- `reserved_workers` limits background work to `max(1, live workers - reserved_workers)`
  concurrent batches per model. The minimum of one means that a model with a single worker has no
  reserved capacity.
- The slack test uses an average. A background batch slower than expected can still make an
  interactive item late; `deadline_margin_ms` is the allowance for that.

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
