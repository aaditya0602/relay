// Package scheduler decides what each worker runs next. Interactive items wait
// in bounded in-memory queues, background items stay in the store, and a batch
// is formed at the moment a worker claims. See docs/scheduling.md.
package scheduler

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"slices"
	"sync"
	"time"

	"go.opentelemetry.io/otel/trace"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

const (
	housekeepingInterval = time.Second
	// A background claim that found nothing, or failed, pauses background work
	// for that model. The pause after errors doubles up to the maximum.
	emptyPause    = 50 * time.Millisecond
	errorPause    = 500 * time.Millisecond
	maxErrorPause = 10 * time.Second
	// A stuck store call must not keep a worker away from interactive work.
	storeClaimTimeout = 2 * time.Second
	// A worker for which every waiting item looks hopeless still runs one of them
	// now and then, or a wrong estimate would never be corrected. The pause since its
	// last batch is this many times the predicted time, within the two bounds.
	probePause    = 4
	minProbePause = time.Second
	maxProbePause = 10 * time.Second
)

var _ core.Scheduler = (*Scheduler)(nil)

// entry is an interactive item from Submit until its outcome is delivered.
type entry struct {
	item     core.Item
	result   chan core.Outcome
	inWindow bool // part of the current length-aware window
	done     bool // outcome delivered or caller gone
}

// account is a flow's position in weighted fair queueing.
type account struct {
	finish float64 // virtual time at which the flow's charged work ends
	missed bool    // a batch was dispatched while this flow was not competing
	epoch  int     // increments when finish jumps forward, which voids old charges
}

// queue holds the per-model state. Arrays are indexed by class.
type queue struct {
	model    string
	items    []*entry // interactive items waiting, oldest first
	accounts [2]account
	fits     map[string]*fit // execution time of both classes, by worker id
	pooled   fit             // over all workers, for one without a history

	bgRows, bgLongest int       // the latest background batch, a guess at the next one
	bgPaused          time.Time // no background claims before this instant
	bgErrors          int       // consecutive failed background claims
}

// lease is a batch held by a worker.
type lease struct {
	id, workerID string
	q            *queue
	class        core.Class
	entries      []*entry // interactive only
	size         int
	tokens       int  // rows times longest row, estimated
	fetching     bool // background batch whose items are still being claimed
	claimed      time.Time
	until        time.Time
	span         trace.Span

	cost, weight float64
	epoch        int
}

type waiter struct {
	workerID string
	models   []string
	grant    chan *lease // buffered; closed without a value to end the claim
}

// closedBatch remembers a settled interactive batch so that late or repeated
// reports are recognised without asking the store.
type closedBatch struct {
	model  string
	forget time.Time
}

type Scheduler struct {
	cfg         config.Config
	store       core.BackgroundStore
	liveWorkers func(model string) int
	m           *metrics.Metrics
	log         *slog.Logger

	leaseFor, maxBatch, maxWait, margin time.Duration
	weights                             [2]float64

	timer *time.Timer // drained by Run, set by wakeAt

	mu       sync.Mutex
	queues   map[string]*queue // fixed set of keys
	items    map[string]*entry // queued or running, by item id
	queued   map[string]int    // waiting items per client
	leases   map[string]*lease // by batch id
	closed   map[string]closedBatch
	waiters  []*waiter // parked claims, longest waiting first
	vtime    float64
	wake     time.Time // when timer fires, zero if unset
	stopping bool
}

// New returns a scheduler for the configured models. liveWorkers and
// store.Backlog are called with the scheduler's lock held: they must be quick
// and must not call back into the scheduler.
func New(cfg config.Config, store core.BackgroundStore, liveWorkers func(model string) int,
	m *metrics.Metrics, log *slog.Logger) *Scheduler {
	s := &Scheduler{
		cfg: cfg, store: store, liveWorkers: liveWorkers, m: m, log: log,
		leaseFor: config.MS(cfg.Leases.LeaseMS),
		maxBatch: config.MS(cfg.Leases.MaxBatchMS),
		maxWait:  config.MS(cfg.Batching.MaxWaitMS),
		margin:   config.MS(cfg.Scheduler.DeadlineMarginMS),
		weights: [2]float64{
			core.Interactive: float64(cfg.Scheduler.InteractiveWeight),
			core.Background:  float64(cfg.Scheduler.BackgroundWeight),
		},
		timer:  time.NewTimer(housekeepingInterval),
		queues: map[string]*queue{},
		items:  map[string]*entry{},
		queued: map[string]int{},
		leases: map[string]*lease{},
		closed: map[string]closedBatch{},
	}
	for name := range cfg.Models {
		s.queues[name] = &queue{model: name, fits: map[string]*fit{}, bgRows: 1, bgLongest: cfg.Batching.BackgroundMaxTokens}
	}
	return s
}

// Run expires deadlines and leases, reacts to new background work and updates
// gauges until ctx ends. Then every waiting caller gets ErrShuttingDown.
func (s *Scheduler) Run(ctx context.Context) {
	tick := time.NewTicker(housekeepingInterval)
	defer tick.Stop()
	defer s.timer.Stop()
	for {
		select {
		case <-ctx.Done():
			s.shutdown()
			return
		case <-s.store.Changed():
		case <-s.timer.C:
		case <-tick.C:
			s.housekeeping()
		}
		s.mu.Lock()
		s.sweep(time.Now())
		s.mu.Unlock()
	}
}

func (s *Scheduler) shutdown() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopping = true
	for _, e := range s.items {
		s.deliver(e, core.Outcome{Err: core.ErrShuttingDown})
	}
	for _, q := range s.queues {
		q.items = nil
	}
	clear(s.queued)
	for _, w := range s.waiters {
		close(w.grant)
	}
	s.waiters = nil
}

func (s *Scheduler) housekeeping() {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	for id, c := range s.closed {
		if now.After(c.forget) {
			delete(s.closed, id)
		}
	}
	for name, q := range s.queues {
		var oldest [2]time.Time
		for _, e := range q.items {
			oldest[core.Interactive] = earliest(oldest[core.Interactive], e.item.Arrived)
		}
		backlog := s.store.Backlog(name)
		if backlog.Pending > 0 {
			oldest[core.Background] = backlog.HeadArrived
		}
		depth := [2]int{core.Interactive: len(q.items), core.Background: backlog.Pending}
		for _, class := range []core.Class{core.Interactive, core.Background} {
			age := 0.0
			if t := oldest[class]; !t.IsZero() {
				age = max(0, now.Sub(t).Seconds())
			}
			s.m.QueueDepth.WithLabelValues(name, class.String()).Set(float64(depth[class]))
			s.m.OldestWait.WithLabelValues(name, class.String()).Set(age)
		}
	}
}

// earliest treats the zero time as unset.
func earliest(a, b time.Time) time.Time {
	if a.IsZero() || b.Before(a) {
		return b
	}
	return a
}

// wakeAt makes Run sweep no later than t.
func (s *Scheduler) wakeAt(t time.Time) {
	if s.wake.IsZero() || t.Before(s.wake) {
		s.wake = t
		s.timer.Reset(time.Until(t))
	}
}

// sweep expires whatever is due, hands out work, and sets the next wake-up.
func (s *Scheduler) sweep(now time.Time) {
	if s.stopping {
		return
	}
	s.wake = time.Time{}
	for _, l := range s.leases {
		if !now.Before(l.until) {
			s.log.Warn("lease expired", "batch_id", l.id, "worker_id", l.workerID, "class", l.class)
			s.drop(l, now, "lease_expired", "the worker did not finish in time")
			continue
		}
		s.wakeAt(l.until)
		for _, e := range l.entries {
			if e.done {
				continue
			}
			if now.Before(e.item.Deadline) {
				s.wakeAt(e.item.Deadline)
			} else {
				s.deliver(e, core.Outcome{Err: core.ErrDeadline})
			}
		}
	}
	for _, q := range s.queues {
		s.expire(q, now)
		for _, e := range q.items {
			s.wakeAt(e.item.Deadline)
		}
	}
	s.dispatch(now)
}

// Submit implements core.Scheduler.
func (s *Scheduler) Submit(item core.Item) (<-chan core.Outcome, error) {
	now := time.Now()
	if item.Arrived.IsZero() {
		item.Arrived = now
	}
	if item.Deadline.IsZero() {
		item.Deadline = now.Add(config.MS(s.cfg.Limits.MaxTimeoutMS))
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	q := s.queues[item.Model]
	quota := s.cfg.QuotaFor(item.ClientID).MaxQueued
	switch {
	case s.stopping:
		return nil, core.ErrShuttingDown
	case q == nil:
		return nil, core.ErrNotFound
	case s.items[item.ID] != nil:
		return nil, fmt.Errorf("item %s is already queued", item.ID)
	case quota > 0 && s.queued[item.ClientID] >= quota:
		return nil, core.ErrQuotaExceeded
	case len(q.items) >= s.cfg.Batching.MaxQueueSize:
		return nil, core.ErrQueueFull
	}
	e := &entry{item: item, result: make(chan core.Outcome, 1)}
	s.items[item.ID] = e
	s.queued[item.ClientID]++
	q.items = append(q.items, e)
	s.wakeAt(item.Deadline)
	s.dispatch(now)
	return e.result, nil
}

// Abandon implements core.Scheduler. No outcome is sent, and a result that
// arrives later is discarded.
func (s *Scheduler) Abandon(itemID string) {
	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	e := s.items[itemID]
	if e == nil {
		return
	}
	q := s.queues[e.item.Model]
	// Callers usually give up at the deadline, a moment before the timer does.
	s.expire(q, now)
	if e.done {
		return
	}
	e.done = true
	delete(s.items, itemID)
	if i := slices.Index(q.items, e); i >= 0 {
		q.items = slices.Delete(q.items, i, i+1)
		s.unqueue(e)
		s.dispatch(now)
	}
}

// Claim implements core.Scheduler. A batch granted in the same instant as ctx
// is cancelled goes back to the queue; one granted as ctx times out is returned,
// because a timeout ends the wait rather than the connection.
func (s *Scheduler) Claim(ctx context.Context, workerID string, models []string) (*core.Batch, error) {
	for {
		l, err := s.await(ctx, workerID, models)
		if l == nil {
			return nil, err
		}
		var items []core.Item
		if l.class == core.Background {
			items, err = s.fetch(ctx, l)
		}

		now := time.Now()
		s.mu.Lock()
		l.fetching = false
		held := s.leases[l.id] == l // the worker may have been released meanwhile
		for _, e := range l.entries {
			items = append(items, e.item)
		}
		if len(items) == 0 {
			s.pauseBackground(l, now, err)
			s.mu.Unlock()
			if !held || ctx.Err() != nil {
				return nil, nil
			}
			continue
		}
		if !held || errors.Is(ctx.Err(), context.Canceled) {
			if held {
				s.undo(l, now)
			}
			s.mu.Unlock()
			if l.class == core.Background {
				s.returnToStore(ctx, l)
			}
			return nil, nil
		}
		b := s.start(l, items, now)
		s.dispatch(now) // the backlog left over is now known
		s.mu.Unlock()
		traceQueueWait(b)
		return b, nil
	}
}

// await parks the worker until it is granted a lease. It returns nil when ctx
// ends or the worker is released.
func (s *Scheduler) await(ctx context.Context, workerID string, models []string) (*lease, error) {
	w := &waiter{workerID: workerID, models: models, grant: make(chan *lease, 1)}
	s.mu.Lock()
	if s.stopping {
		s.mu.Unlock()
		return nil, core.ErrShuttingDown
	}
	s.waiters = append(s.waiters, w)
	s.dispatch(time.Now())
	s.mu.Unlock()

	select {
	case l := <-w.grant:
		return l, s.stopErr(l)
	case <-ctx.Done():
	}
	s.mu.Lock()
	i := slices.Index(s.waiters, w)
	if i >= 0 {
		s.waiters = slices.Delete(s.waiters, i, i+1)
	}
	s.mu.Unlock()
	if i >= 0 {
		return nil, nil
	}
	l := <-w.grant // granted or closed before the lock was taken
	return l, s.stopErr(l)
}

func (s *Scheduler) stopErr(l *lease) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if l == nil && s.stopping {
		return core.ErrShuttingDown
	}
	return nil
}

// fetch claims the items of a background batch from the store.
func (s *Scheduler) fetch(ctx context.Context, l *lease) ([]core.Item, error) {
	// Cancelling a claim halfway could leave items leased to nobody.
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), storeClaimTimeout)
	defer cancel()
	b := s.cfg.Batching
	items, err := s.store.ClaimBatch(ctx, core.BackgroundClaim{
		BatchID: l.id, WorkerID: l.workerID, Model: l.q.model,
		MaxItems: b.BackgroundMaxBatchSize, MaxTokens: b.BackgroundMaxTokens,
		LengthAware: b.LengthAware, Lease: s.leaseFor,
	})
	if err != nil {
		s.log.Error("claiming background work", "model", l.q.model, "error", err)
		return nil, err
	}
	return items, nil
}

func (s *Scheduler) returnToStore(ctx context.Context, l *lease) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), storeClaimTimeout)
	defer cancel()
	cause := core.ItemError{Code: "claim_cancelled", Message: "the worker went away before the batch was delivered", Retryable: true}
	if err := s.store.FailBatch(ctx, l.workerID, l.id, cause); err != nil {
		s.log.Error("returning an undelivered batch", "batch_id", l.id, "error", err)
	}
}

// pauseBackground gives up a background lease whose claim produced no items.
func (s *Scheduler) pauseBackground(l *lease, now time.Time, err error) {
	delete(s.leases, l.id)
	s.recharge(l, 0)
	pause := emptyPause
	if err != nil {
		pause = min(errorPause<<min(l.q.bgErrors, 10), maxErrorPause)
		l.q.bgErrors++
	} else {
		l.q.bgErrors = 0
	}
	l.q.bgPaused = now.Add(pause)
	s.dispatch(now)
}

// undo reverses a grant that never reached the worker.
func (s *Scheduler) undo(l *lease, now time.Time) {
	delete(s.leases, l.id)
	s.recharge(l, 0)
	var back []*entry
	for _, e := range l.entries {
		if !e.done {
			e.item.Attempts--
			back = append(back, e)
		}
	}
	s.requeue(l.q, back)
	s.dispatch(now)
}

// start turns a confirmed lease into the batch sent to the worker.
func (s *Scheduler) start(l *lease, items []core.Item, now time.Time) *core.Batch {
	tokens, longest := 0, 0
	for _, it := range items {
		tokens += it.EstTokens
		longest = max(longest, it.EstTokens)
	}
	l.size = len(items)
	if l.class == core.Background {
		l.q.bgErrors = 0
		l.q.bgRows, l.q.bgLongest = len(items), longest
		s.recharge(l, s.cost(len(items), longest))
		l.tokens = len(items) * longest
	}
	model, class := l.q.model, l.class.String()
	s.m.Batches.WithLabelValues(model, class).Inc()
	s.m.BatchSize.WithLabelValues(model, class).Observe(float64(len(items)))
	wait := s.m.QueueWait.WithLabelValues(model, class)
	for _, it := range items {
		wait.Observe(max(0, now.Sub(it.Arrived).Seconds()))
	}
	b := &core.Batch{
		ID: l.id, Model: model, Class: l.class, WorkerID: l.workerID,
		Items: items, ClaimedAt: l.claimed, LeaseUntil: l.until,
	}
	l.span = startBatchSpan(b, s.cfg.Scheduler.Policy, tokens)
	return b
}

// dispatch offers work to every parked worker, longest waiting first. It must
// be called after any change that could make work available, and registers a
// wake-up for the ones it leaves parked.
func (s *Scheduler) dispatch(now time.Time) {
	if s.stopping {
		return
	}
	s.waiters = slices.DeleteFunc(s.waiters, func(w *waiter) bool {
		flows := s.flows(w.workerID, w.models, now)
		i := choose(s.cfg.Scheduler.Policy, now, s.margin, flows)
		if i < 0 {
			for _, f := range flows {
				if !f.ready {
					s.wakeAt(f.readyAt)
				}
			}
			return false
		}
		w.grant <- s.grant(w.workerID, flows, i, now)
		return true
	})
}

// flows lists what a worker serving models could run.
func (s *Scheduler) flows(workerID string, models []string, now time.Time) []flow {
	var out []flow
	for _, name := range models {
		q := s.queues[name]
		if q == nil {
			continue
		}
		if f, ok := s.interactiveFlow(q, workerID, now); ok {
			out = append(out, f)
		}
		if backlog := s.store.Backlog(name); s.mayRunBackground(q, backlog.Pending, now) {
			out = append(out, flow{q: q, class: core.Background, exec: q.estimate(workerID).cautious(q.bgRows * q.bgLongest),
				head: backlog.HeadArrived, ready: true})
		}
	}
	for i := range out {
		a := &out[i].q.accounts[out[i].class]
		if a.missed && a.finish < s.vtime {
			a.finish = s.vtime
			a.epoch++
		}
		a.missed = false
		out[i].tag = a.finish
	}
	return out
}

// interactiveFlow describes the waiting interactive items as seen by one worker.
// It reports false if there is nothing this worker could finish in time.
func (s *Scheduler) interactiveFlow(q *queue, workerID string, now time.Time) (flow, bool) {
	l := s.limits(q, workerID, now)
	possible := false
	var probe *entry // the item closest to making it
	closest, quickest := 0.0, math.Inf(1)
	for _, e := range q.items {
		if b, _ := l.budget(e); b >= 0 {
			possible = true
			break
		}
		alone := l.estimate.seconds(e.item.EstTokens)
		quickest = min(quickest, alone)
		if spare := l.slack(e) - alone; l.slack(e) > 0 && (probe == nil || spare > closest) {
			probe, closest = e, spare
		}
	}
	if !possible && probe != nil {
		due := now
		if f := q.fits[workerID]; f != nil {
			pause := time.Duration(probePause * quickest * float64(time.Second))
			due = f.updated.Add(min(max(pause, minProbePause), maxProbePause))
		}
		if !now.Before(due) {
			return flow{q: q, class: core.Interactive, head: probe.item.Arrived, urgent: probe.item.Deadline,
				ready: true, readyAt: now, probe: probe}, true
		}
		s.wakeAt(due)
	}
	s.expire(q, now)
	if !possible || len(q.items) == 0 {
		return flow{}, false
	}
	f := flow{q: q, class: core.Interactive}
	longest := 0
	for _, e := range q.items {
		f.head = earliest(f.head, e.item.Arrived)
		f.urgent = earliest(f.urgent, e.item.Deadline)
		longest = max(longest, e.item.EstTokens)
	}
	full := l.fullRows(longest)
	rows := min(len(q.items), full)
	f.exec = l.estimate.cautious(rows * longest)
	f.readyAt = readyAt(f.head, f.urgent, s.maxWait, f.exec, s.margin)
	f.ready = rows == full || !now.Before(f.readyAt)
	return f, true
}

func (s *Scheduler) limits(q *queue, workerID string, now time.Time) limits {
	return limits{
		rows: s.cfg.Batching.MaxBatchSize, tokens: s.cfg.Batching.MaxBatchTokens,
		workers: max(1, s.liveWorkers(q.model)), estimate: q.estimate(workerID), margin: s.margin, now: now,
	}
}

// estimate is the worker's own, or the average over all workers for a new one.
func (q *queue) estimate(workerID string) estimate {
	if f := q.fits[workerID]; f != nil {
		return f.estimate()
	}
	return q.pooled.estimate()
}

func (s *Scheduler) mayRunBackground(q *queue, pending int, now time.Time) bool {
	if pending == 0 {
		return false
	}
	if now.Before(q.bgPaused) {
		s.wakeAt(q.bgPaused)
		return false
	}
	running, fetching := 0, 0
	for _, l := range s.leases {
		if l.q == q && l.class == core.Background {
			running++
			if l.fetching {
				fetching++
			}
		}
	}
	// Items being claimed right now still count as pending.
	if pending <= fetching*s.cfg.Batching.BackgroundMaxBatchSize || q.bgErrors > 0 && fetching > 0 {
		return false
	}
	reserved := s.cfg.Scheduler.ReservedWorkers
	return reserved <= 0 || running < max(1, s.liveWorkers(q.model)-reserved)
}

// grant leases a batch from flows[i] to the worker and charges the flow for it.
func (s *Scheduler) grant(workerID string, flows []flow, i int, now time.Time) *lease {
	q, class := flows[i].q, flows[i].class
	l := &lease{
		id: "b-" + rand.Text(), workerID: workerID, q: q, class: class,
		claimed: now, until: now.Add(s.leaseFor), span: noSpan,
	}
	cost := s.cost(q.bgRows, q.bgLongest)
	if class == core.Background {
		l.fetching = true
	} else {
		if s.cfg.Scheduler.Policy == "deadline" {
			slices.SortStableFunc(q.items, func(a, b *entry) int { return a.item.Deadline.Compare(b.item.Deadline) })
		}
		if p := flows[i].probe; p != nil {
			l.entries = []*entry{p}
			q.items = slices.DeleteFunc(q.items, func(e *entry) bool { return e == p })
		} else {
			l.entries, q.items = form(q.items, s.limits(q, workerID, now), s.cfg.Batching.LengthAware)
		}
		longest := 0
		for _, e := range l.entries {
			s.unqueue(e)
			e.item.Attempts++
			longest = max(longest, e.item.EstTokens)
		}
		cost = s.cost(len(l.entries), longest)
		l.tokens = len(l.entries) * longest
	}
	s.leases[l.id] = l
	s.wakeAt(l.until)
	s.charge(l, flows, i, cost)
	return l
}

// cost is what a batch is charged under the weighted policy.
func (s *Scheduler) cost(rows, longest int) float64 {
	if s.cfg.Scheduler.CostUnit == "batches" {
		return 1
	}
	return float64(max(1, rows*longest))
}

// charge advances virtual time to the start of the chosen flow's batch and the
// flow past its end. The class weight is split evenly over the flows of that
// class that competed for this worker.
func (s *Scheduler) charge(l *lease, flows []flow, i int, cost float64) {
	peers := 0
	for _, q := range s.queues {
		for class := range q.accounts {
			q.accounts[class].missed = true
		}
	}
	for _, f := range flows {
		f.q.accounts[f.class].missed = false
		if f.class == l.class {
			peers++
		}
	}
	a := &l.q.accounts[l.class]
	s.vtime = max(s.vtime, a.finish)
	l.cost, l.weight, l.epoch = cost, s.weights[l.class]/float64(peers), a.epoch
	a.finish += cost / l.weight
}

// recharge replaces the cost of a batch once a better figure is known.
func (s *Scheduler) recharge(l *lease, cost float64) {
	if a := &l.q.accounts[l.class]; a.epoch == l.epoch {
		a.finish += (cost - l.cost) / l.weight
	}
	l.cost = cost
}

// Complete implements core.Scheduler.
func (s *Scheduler) Complete(ctx context.Context, r core.BatchReport) (accepted, stale int, err error) {
	s.mu.Lock()
	l, settled, model := s.interactive(r.WorkerID, r.BatchID)
	if settled {
		s.mu.Unlock()
		s.countItems(model, "stale", len(r.Results))
		return 0, len(r.Results), nil
	}
	if l == nil {
		s.mu.Unlock()
		if accepted, stale, err = s.store.CompleteBatch(ctx, r); err != nil {
			return 0, 0, err
		}
		s.settleBackground(r.WorkerID, r.BatchID, &r)
		return accepted, stale, nil
	}
	defer s.mu.Unlock()

	now := time.Now()
	s.close(l, now, "")
	s.measure(l, r, now)
	results := make(map[string]core.ItemResult, len(r.Results))
	for _, res := range r.Results {
		if _, dup := results[res.ItemID]; !dup {
			results[res.ItemID] = res
		}
	}
	var back []*entry
	for _, e := range l.entries {
		res, ok := results[e.item.ID]
		switch {
		case e.done:
			if ok {
				stale++
			}
		case !ok:
			back = s.retry(back, l, e, now, "error",
				core.ItemError{Code: "missing_result", Message: "the worker returned no result for this item", Retryable: true})
		case res.Err != nil && res.Err.Retryable:
			accepted++
			back = s.retry(back, l, e, now, "error", *res.Err)
		default:
			accepted++
			s.finish(l, e, res, r.ModelRevision)
		}
	}
	s.countItems(l.q.model, "stale", stale)
	s.requeue(l.q, back)
	s.dispatch(now)
	return accepted, stale, nil
}

// Fail implements core.Scheduler.
func (s *Scheduler) Fail(ctx context.Context, workerID, batchID string, cause core.ItemError) error {
	s.mu.Lock()
	l, settled, _ := s.interactive(workerID, batchID)
	if settled {
		s.mu.Unlock()
		return nil
	}
	if l == nil {
		s.mu.Unlock()
		if err := s.store.FailBatch(ctx, workerID, batchID, cause); err != nil {
			return err
		}
		s.settleBackground(workerID, batchID, nil)
		return nil
	}
	defer s.mu.Unlock()
	now := time.Now()
	s.close(l, now, cause.Code)
	s.giveBack(l, now, "error", cause)
	s.dispatch(now)
	return nil
}

// Renew implements core.Scheduler. Past max_batch_ms the lease is left to expire.
func (s *Scheduler) Renew(ctx context.Context, workerID, batchID string) error {
	now := time.Now()
	s.mu.Lock()
	l, settled, _ := s.interactive(workerID, batchID)
	if settled {
		s.mu.Unlock()
		return core.ErrNotFound
	}
	if l != nil {
		l.until = earliest(l.claimed.Add(s.maxBatch), now.Add(s.leaseFor))
		s.mu.Unlock()
		return nil
	}
	extend := s.leaseFor
	if l = s.leases[batchID]; l != nil {
		extend = min(extend, l.claimed.Add(s.maxBatch).Sub(now))
	}
	s.mu.Unlock()
	if extend <= 0 {
		return nil
	}
	if err := s.store.RenewLease(ctx, workerID, batchID, extend); err != nil {
		return err
	}
	if l != nil {
		s.mu.Lock()
		l.until = now.Add(extend)
		s.mu.Unlock()
	}
	return nil
}

// ReleaseWorker implements core.Scheduler. It also ends the worker's parked claims.
func (s *Scheduler) ReleaseWorker(ctx context.Context, workerID string) {
	now := time.Now()
	s.mu.Lock()
	s.waiters = slices.DeleteFunc(s.waiters, func(w *waiter) bool {
		if w.workerID != workerID {
			return false
		}
		close(w.grant)
		return true
	})
	for _, q := range s.queues {
		delete(q.fits, workerID)
	}
	for _, l := range s.leases {
		if l.workerID == workerID {
			s.drop(l, now, "worker_lost", "the worker went away")
		}
	}
	s.dispatch(now)
	s.mu.Unlock()
	if err := s.store.ReleaseWorker(ctx, workerID); err != nil {
		s.log.Error("releasing background work", "worker_id", workerID, "error", err)
	}
}

// interactive looks up an interactive batch. settled means there is nothing
// left to do for it: it has ended, or it belongs to another worker. A nil lease
// that is not settled is background, or older than this process.
func (s *Scheduler) interactive(workerID, batchID string) (l *lease, settled bool, model string) {
	if c, ok := s.closed[batchID]; ok {
		return nil, true, c.model
	}
	l = s.leases[batchID]
	if l == nil || l.class == core.Background {
		return nil, false, ""
	}
	return l, l.workerID != workerID, l.q.model
}

// settleBackground forgets a background batch the store has settled. r is nil
// when it failed.
func (s *Scheduler) settleBackground(workerID, batchID string, r *core.BatchReport) {
	s.mu.Lock()
	defer s.mu.Unlock()
	l := s.leases[batchID]
	if l == nil || l.workerID != workerID {
		return
	}
	now := time.Now()
	if r != nil {
		s.close(l, now, "")
		s.measure(l, *r, now)
	} else {
		s.close(l, now, "batch_failed")
	}
	s.dispatch(now)
}

// close ends a lease. failure is empty for a completed batch.
func (s *Scheduler) close(l *lease, now time.Time, failure string) {
	delete(s.leases, l.id)
	if l.class == core.Interactive {
		s.closed[l.id] = closedBatch{l.q.model, now.Add(s.maxBatch)}
	}
	endBatchSpan(l.span, failure)
}

// drop ends a lease whose worker is not going to report.
func (s *Scheduler) drop(l *lease, now time.Time, reason, message string) {
	s.close(l, now, reason)
	s.giveBack(l, now, reason, core.ItemError{Code: reason, Message: message, Retryable: true})
}

// measure learns from a completed batch.
func (s *Scheduler) measure(l *lease, r core.BatchReport, now time.Time) {
	if r.PaddedTokens > 0 && s.cfg.Scheduler.CostUnit == "tokens" {
		s.recharge(l, float64(r.PaddedTokens))
	}
	// Claim to completion includes the round trip, which deadlines pay for too.
	took := now.Sub(l.claimed)
	if l.q.fits[l.workerID] == nil {
		l.q.fits[l.workerID] = &fit{}
	}
	l.q.fits[l.workerID].add(l.tokens, took, now)
	l.q.pooled.add(l.tokens, took, now)
	model, class := l.q.model, l.class.String()
	s.m.Execution.WithLabelValues(model, class).Observe(r.TotalMS / 1000)
	s.m.Tokens.WithLabelValues(model, class, "actual").Add(float64(r.ActualTokens))
	s.m.Tokens.WithLabelValues(model, class, "padding").Add(float64(max(0, r.PaddedTokens-r.ActualTokens)))
}

// giveBack settles every unfinished item of a failed interactive batch.
func (s *Scheduler) giveBack(l *lease, now time.Time, reason string, cause core.ItemError) {
	var back []*entry
	for _, e := range l.entries {
		switch {
		case e.done:
		case cause.Retryable:
			back = s.retry(back, l, e, now, reason, cause)
		default:
			s.finish(l, e, core.ItemResult{ItemID: e.item.ID, Err: &cause}, "")
		}
	}
	s.requeue(l.q, back)
}

// retry appends e to back if it may run again, and otherwise tells its caller.
func (s *Scheduler) retry(back []*entry, l *lease, e *entry, now time.Time, reason string, cause core.ItemError) []*entry {
	switch {
	case !now.Before(e.item.Deadline):
		s.deliver(e, core.Outcome{Err: core.ErrDeadline})
	case e.item.Attempts >= s.cfg.Leases.InteractiveTries:
		s.finish(l, e, core.ItemResult{ItemID: e.item.ID, Err: &cause}, "")
	default:
		s.m.Retries.WithLabelValues(l.q.model, core.Interactive.String(), reason).Inc()
		back = append(back, e)
	}
	return back
}

// requeue puts items back at the front, in their original order.
func (s *Scheduler) requeue(q *queue, back []*entry) {
	if len(back) == 0 {
		return
	}
	for _, e := range back {
		s.queued[e.item.ClientID]++
	}
	q.items = append(back, q.items...)
}

func (s *Scheduler) unqueue(e *entry) {
	client := e.item.ClientID
	if s.queued[client]--; s.queued[client] == 0 {
		delete(s.queued, client)
	}
}

// expire drops waiting items that are past their deadline, or would be by the
// time the fastest worker had run them alone.
func (s *Scheduler) expire(q *queue, now time.Time) {
	estimates := []estimate{q.pooled.estimate()}
	for _, f := range q.fits {
		estimates = append(estimates, f.estimate())
	}
	q.items = slices.DeleteFunc(q.items, func(e *entry) bool {
		slack := e.item.Deadline.Sub(now).Seconds()
		if slack > 0 && slices.ContainsFunc(estimates, func(est estimate) bool { return est.seconds(e.item.EstTokens) <= slack }) {
			return false
		}
		s.unqueue(e)
		s.m.Expired.WithLabelValues(q.model).Inc()
		s.deliver(e, core.Outcome{Err: core.ErrDeadline})
		return true
	})
}

// finish delivers a final result, successful or not.
func (s *Scheduler) finish(l *lease, e *entry, res core.ItemResult, revision string) {
	outcome := "ok"
	if res.Err != nil {
		outcome = "failed"
	}
	s.countItems(l.q.model, outcome, 1)
	s.deliver(e, core.Outcome{
		Result: res, ModelRevision: revision, BatchID: l.id, BatchSize: l.size,
		QueueTime: l.claimed.Sub(e.item.Arrived),
	})
}

// deliver sends the only outcome e will ever have.
func (s *Scheduler) deliver(e *entry, o core.Outcome) {
	e.done = true
	delete(s.items, e.item.ID)
	e.result <- o
}

func (s *Scheduler) countItems(model, outcome string, n int) {
	if n > 0 {
		s.m.Items.WithLabelValues(model, core.Interactive.String(), outcome).Add(float64(n))
	}
}
