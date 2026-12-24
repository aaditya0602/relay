package scheduler

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

const (
	ms    = time.Millisecond
	model = "minilm"
	other = "sst2"
)

type storeLease struct {
	worker string
	items  []core.Item
	until  time.Time
}

// fakeStore keeps background work in memory. Items whose lease ends without a
// completion go back to the queue, without a limit on attempts.
type fakeStore struct {
	mu       sync.Mutex
	pending  map[string][]core.Item
	leases   map[string]storeLease
	done     map[string]int // completions committed per item
	changed  chan struct{}
	claims   []core.BackgroundClaim
	calls    []string // "op worker batch"
	renewals []time.Duration
	err      error         // returned by ClaimBatch
	delay    time.Duration // time taken by ClaimBatch
	hidden   bool          // ClaimBatch finds nothing although Backlog reports work
}

func newStore() *fakeStore {
	return &fakeStore{pending: map[string][]core.Item{}, leases: map[string]storeLease{},
		done: map[string]int{}, changed: make(chan struct{}, 1)}
}

func (f *fakeStore) signal() {
	select {
	case f.changed <- struct{}{}:
	default:
	}
}

func (f *fakeStore) add(items ...core.Item) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, it := range items {
		f.pending[it.Model] = append(f.pending[it.Model], it)
	}
	f.signal()
}

// addJob submits n items of the given size now.
func (f *fakeStore) addJob(name string, n, tokens int) {
	items := make([]core.Item, n)
	for i := range items {
		items[i] = core.Item{ID: fmt.Sprintf("%s-bg-%d-%d", name, time.Now().UnixNano(), i), Model: name,
			Class: core.Background, EstTokens: tokens, Arrived: time.Now()}
	}
	f.add(items...)
}

func (f *fakeStore) Backlog(name string) core.Backlog {
	f.mu.Lock()
	defer f.mu.Unlock()
	b := core.Backlog{Pending: len(f.pending[name])}
	if b.Pending > 0 {
		b.HeadArrived = f.pending[name][0].Arrived
	}
	return b
}

func (f *fakeStore) Changed() <-chan struct{} { return f.changed }

func (f *fakeStore) ClaimBatch(ctx context.Context, c core.BackgroundClaim) ([]core.Item, error) {
	select {
	case <-time.After(f.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.claims = append(f.claims, c)
	if f.err != nil || f.hidden {
		return nil, f.err
	}
	n, tokens := 0, 0
	for _, it := range f.pending[c.Model] {
		if tokens += it.EstTokens; n == c.MaxItems || n > 0 && tokens > c.MaxTokens {
			break
		}
		n++
	}
	items := slices.Clone(f.pending[c.Model][:n])
	f.pending[c.Model] = f.pending[c.Model][n:]
	if n > 0 {
		f.leases[c.BatchID] = storeLease{c.WorkerID, items, time.Now().Add(c.Lease)}
	}
	return items, nil
}

func (f *fakeStore) release(id string) {
	for _, it := range f.leases[id].items {
		f.pending[it.Model] = append(f.pending[it.Model], it)
	}
	delete(f.leases, id)
	f.signal()
}

func (f *fakeStore) CompleteBatch(_ context.Context, r core.BatchReport) (accepted, stale int, err error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "complete "+r.WorkerID+" "+r.BatchID)
	l, ok := f.leases[r.BatchID]
	if !ok || l.worker != r.WorkerID {
		return 0, len(r.Results), nil
	}
	delete(f.leases, r.BatchID)
	for _, it := range l.items {
		f.done[it.ID]++
	}
	return len(l.items), 0, nil
}

func (f *fakeStore) FailBatch(_ context.Context, worker, id string, _ core.ItemError) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "fail "+worker+" "+id)
	f.release(id)
	return nil
}

func (f *fakeStore) RenewLease(_ context.Context, worker, id string, d time.Duration) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "renew "+worker+" "+id)
	f.renewals = append(f.renewals, d)
	l, ok := f.leases[id]
	if !ok {
		return core.ErrNotFound
	}
	l.until = time.Now().Add(d)
	f.leases[id] = l
	return nil
}

func (f *fakeStore) ReleaseWorker(_ context.Context, worker string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "release "+worker)
	for id, l := range f.leases {
		if l.worker == worker {
			f.release(id)
		}
	}
	return nil
}

// reap returns expired leases to the queue.
func (f *fakeStore) reap() {
	f.mu.Lock()
	defer f.mu.Unlock()
	for id, l := range f.leases {
		if !time.Now().Before(l.until) {
			f.release(id)
		}
	}
}

func (f *fakeStore) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

// env is a running scheduler inside a synctest bubble, whose clock is fake.
type env struct {
	t     *testing.T
	s     *Scheduler
	store *fakeStore
	m     *metrics.Metrics
	live  int
	stop  context.CancelFunc
	n     int
}

func start(t *testing.T, edit func(*config.Config)) *env {
	cfg := config.Default()
	cfg.Batching.MaxBatchSize, cfg.Batching.BackgroundMaxBatchSize = 4, 4
	cfg.Batching.LengthAware = false
	cfg.Limits.Default.MaxQueued = 0
	if edit != nil {
		edit(&cfg)
	}
	e := &env{t: t, store: newStore(), m: metrics.New(prometheus.NewRegistry()), live: 1}
	e.s = New(cfg, e.store, func(string) int { return e.live }, e.m, slog.New(slog.NewTextHandler(io.Discard, nil)))
	ctx, cancel := context.WithCancel(t.Context())
	e.stop = cancel
	go e.s.Run(ctx)
	return e
}

func policy(name string) func(*config.Config) {
	return func(c *config.Config) { c.Scheduler.Policy = name }
}

// submit queues one item with a generated id and the given time to live.
func (e *env) submit(name string, tokens int, ttl time.Duration) (string, <-chan core.Outcome) {
	e.t.Helper()
	e.n++
	id := fmt.Sprintf("i%d", e.n)
	ch, err := e.s.Submit(core.Item{ID: id, ClientID: "c", Model: name, EstTokens: tokens,
		Arrived: time.Now(), Deadline: time.Now().Add(ttl)})
	if err != nil {
		e.t.Fatal(err)
	}
	return id, ch
}

func (e *env) submitN(n int) []<-chan core.Outcome {
	e.t.Helper()
	out := make([]<-chan core.Outcome, n)
	for i := range out {
		_, out[i] = e.submit(model, 10, time.Minute)
	}
	return out
}

// claim waits up to a minute for a batch.
func (e *env) claim(worker string, models ...string) *core.Batch {
	e.t.Helper()
	b := e.poll(time.Minute, worker, models...)
	if b == nil {
		e.t.Fatal("no batch")
	}
	return b
}

func (e *env) poll(wait time.Duration, worker string, models ...string) *core.Batch {
	e.t.Helper()
	if len(models) == 0 {
		models = []string{model}
	}
	ctx, cancel := context.WithTimeout(e.t.Context(), wait)
	defer cancel()
	b, err := e.s.Claim(ctx, worker, models)
	if err != nil {
		e.t.Fatal(err)
	}
	return b
}

// report is a successful completion of b.
func report(b *core.Batch) core.BatchReport {
	r := core.BatchReport{WorkerID: b.WorkerID, BatchID: b.ID, ModelRevision: "rev"}
	longest := 0
	for _, it := range b.Items {
		r.Results = append(r.Results, core.ItemResult{ItemID: it.ID, Label: "ok"})
		r.ActualTokens += it.EstTokens
		longest = max(longest, it.EstTokens)
	}
	r.PaddedTokens = longest * len(b.Items)
	return r
}

func (e *env) complete(r core.BatchReport) (accepted, stale int) {
	e.t.Helper()
	accepted, stale, err := e.s.Complete(e.t.Context(), r)
	if err != nil {
		e.t.Fatal(err)
	}
	return accepted, stale
}

func (e *env) fail(b *core.Batch, retryable bool) {
	e.t.Helper()
	cause := core.ItemError{Code: "boom", Message: "it broke", Retryable: retryable}
	if err := e.s.Fail(e.t.Context(), b.WorkerID, b.ID, cause); err != nil {
		e.t.Fatal(err)
	}
}

func ids(b *core.Batch) []string {
	var out []string
	for _, it := range b.Items {
		out = append(out, it.ID)
	}
	return out
}

func (e *env) wantIDs(b *core.Batch, want ...string) {
	e.t.Helper()
	if !slices.Equal(ids(b), want) {
		e.t.Fatalf("batch has %v, want %v", ids(b), want)
	}
}

// outcome returns what the caller has received so far.
func (e *env) outcome(ch <-chan core.Outcome) core.Outcome {
	e.t.Helper()
	select {
	case o := <-ch:
		select {
		case <-ch:
			e.t.Fatal("second outcome for one item")
		default:
		}
		return o
	default:
		e.t.Fatal("no outcome yet")
		panic("unreachable")
	}
}

func (e *env) pending(ch <-chan core.Outcome) {
	e.t.Helper()
	select {
	case o := <-ch:
		e.t.Fatalf("unexpected outcome %+v", o)
	default:
	}
}

// empty checks that no item, lease, quota count or parked claim is left behind.
func (e *env) empty() {
	e.t.Helper()
	e.s.mu.Lock()
	defer e.s.mu.Unlock()
	waiting := 0
	for _, q := range e.s.queues {
		waiting += len(q.items)
	}
	if waiting+len(e.s.items)+len(e.s.queued)+len(e.s.leases)+len(e.s.waiters) != 0 {
		e.t.Errorf("left behind: %d waiting, %d items, %d quota counts, %d leases, %d parked claims",
			waiting, len(e.s.items), len(e.s.queued), len(e.s.leases), len(e.s.waiters))
	}
}

var errStore = errors.New("store unavailable")

func (f *fakeStore) doneItems() map[string]int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return maps.Clone(f.done)
}
