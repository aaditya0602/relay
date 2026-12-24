package jobs

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

const model = "m"

func testConfig() config.Config {
	c := config.Default()
	c.Leases.RetryBackoffMS = 40
	c.Leases.ReapIntervalMS = 20
	return c
}

// testURL creates a schema for this test and returns a URL that selects it.
func testURL(t testing.TB) string {
	base := os.Getenv("RELAY_TEST_DATABASE_URL")
	if base == "" {
		t.Skip("RELAY_TEST_DATABASE_URL is not set")
	}
	ctx := context.Background()
	schema := fmt.Sprintf("jobs_test_%016x", rand.Uint64())
	admin := func(sql string) {
		conn, err := pgx.Connect(ctx, base)
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close(ctx)
		if _, err := conn.Exec(ctx, sql); err != nil {
			t.Error(err)
		}
	}
	admin("CREATE SCHEMA " + schema)
	t.Cleanup(func() { admin("DROP SCHEMA " + schema + " CASCADE") })
	u, err := url.Parse(base)
	if err != nil {
		t.Fatal(err)
	}
	q := u.Query()
	q.Set("search_path", schema)
	u.RawQuery = q.Encode()
	return u.String()
}

func open(t testing.TB, url string, cfg config.Config) *Store {
	t.Helper()
	s, err := Open(context.Background(), url, cfg, metrics.New(prometheus.NewRegistry()), slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return s
}

func newStore(t testing.TB) *Store { return open(t, testURL(t), testConfig()) }

// run starts the maintenance loop for the rest of the test.
func run(t testing.TB, s *Store) {
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { s.Run(ctx); close(done) }()
	t.Cleanup(func() { cancel(); <-done })
}

func inputs(n int) []string {
	in := make([]string, n)
	for i := range in {
		in[i] = fmt.Sprintf("input %d", i)
	}
	return in
}

func newJob(client string, in []string, tokens ...int) core.NewJob {
	if tokens == nil {
		tokens = slices.Repeat([]int{10}, len(in))
	}
	return core.NewJob{ClientID: client, Model: model, Inputs: in, EstTokens: tokens}
}

func create(t testing.TB, s *Store, j core.NewJob) core.Job {
	t.Helper()
	job, created, err := s.Create(t.Context(), j)
	if err != nil || !created {
		t.Fatalf("Create: created=%v err=%v", created, err)
	}
	return job
}

func claimOf(worker, batch string, maxItems int) core.BackgroundClaim {
	return core.BackgroundClaim{BatchID: batch, WorkerID: worker, Model: model,
		MaxItems: maxItems, MaxTokens: 1 << 30, Lease: time.Minute}
}

func claim(t testing.TB, s *Store, c core.BackgroundClaim, want int) []core.Item {
	t.Helper()
	items, err := s.ClaimBatch(t.Context(), c)
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != want {
		t.Fatalf("claimed %d items, want %d", len(items), want)
	}
	return items
}

func texts(items []core.Item) []string {
	var out []string
	for _, i := range items {
		out = append(out, i.Input)
	}
	return out
}

// vectorFor derives a vector from the input, so a result can be traced to it.
func vectorFor(input string) []float32 {
	v := []float32{float32(len(input))}
	for _, b := range []byte(input) {
		v = append(v, float32(b)/3)
	}
	return v
}

func report(worker, batch string, items []core.Item) core.BatchReport {
	r := core.BatchReport{WorkerID: worker, BatchID: batch, ModelRevision: "r1"}
	for _, i := range items {
		r.Results = append(r.Results, core.ItemResult{ItemID: i.ID, Vector: vectorFor(i.Input)})
	}
	return r
}

func reportError(worker, batch string, items []core.Item, retryable bool) core.BatchReport {
	r := core.BatchReport{WorkerID: worker, BatchID: batch}
	for _, i := range items {
		r.Results = append(r.Results, core.ItemResult{ItemID: i.ID,
			Err: &core.ItemError{Code: "bad", Message: "nul \x00 byte", Retryable: retryable}})
	}
	return r
}

func complete(t testing.TB, s *Store, r core.BatchReport, accepted, stale int) {
	t.Helper()
	a, st, err := s.CompleteBatch(t.Context(), r)
	if err != nil || a != accepted || st != stale {
		t.Fatalf("CompleteBatch = %d accepted, %d stale, %v; want %d, %d", a, st, err, accepted, stale)
	}
}

func checkJob(t testing.TB, s *Store, job core.Job, state core.JobState, completed, failed int) core.Job {
	t.Helper()
	j, err := s.Get(t.Context(), job.ClientID, job.ID)
	if err != nil {
		t.Fatal(err)
	}
	if j.State != state || j.Completed != completed || j.Failed != failed {
		t.Fatalf("job is %s with %d completed and %d failed, want %s, %d, %d",
			j.State, j.Completed, j.Failed, state, completed, failed)
	}
	if finished := state != core.JobQueued && state != core.JobRunning; finished != (j.FinishedAt != nil) {
		t.Fatalf("state %s with finished_at %v", j.State, j.FinishedAt)
	}
	return j
}

func results(t testing.TB, s *Store, job core.Job) []core.StoredResult {
	t.Helper()
	r, err := s.Results(t.Context(), job.ClientID, job.ID, -1, job.Total)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func exec(t testing.TB, s *Store, sql string, args ...any) {
	t.Helper()
	if _, err := s.pool.Exec(t.Context(), sql, args...); err != nil {
		t.Fatal(err)
	}
}

func pending(t testing.TB, s *Store, want int) {
	t.Helper()
	if got := s.Backlog(model).Pending; got != want {
		t.Fatalf("backlog is %d, want %d", got, want)
	}
}

func eventually(t testing.TB, what string, ok func() bool) {
	t.Helper()
	for end := time.Now().Add(10 * time.Second); !ok(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

func TestLifeCycle(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	in := []string{"a", "with \x00 nul", "bad"}
	job := create(t, s, newJob("c", in))
	if !strings.HasPrefix(job.ID, "job_") || job.State != core.JobQueued || job.Total != 3 || job.CreatedAt.IsZero() {
		t.Fatalf("unexpected job %+v", job)
	}
	select {
	case <-s.Changed():
	default:
		t.Fatal("Changed was not signalled")
	}
	if b := s.Backlog(model); b.Pending != 3 || !b.HeadArrived.Equal(job.CreatedAt) {
		t.Fatalf("unexpected backlog %+v", b)
	}

	first := claim(t, s, claimOf("w", "b1", 2), 2)
	if i := first[1]; i.Input != in[1] || i.ClientID != "c" || i.Model != model || i.Class != core.Background ||
		i.EstTokens != 10 || i.Attempts != 1 || !i.Arrived.Equal(job.CreatedAt) {
		t.Fatalf("unexpected item %+v", i)
	}
	pending(t, s, 1)
	if j := checkJob(t, s, job, core.JobRunning, 0, 0); j.StartedAt == nil {
		t.Fatal("started_at is not set")
	}
	complete(t, s, report("w", "b1", first), 2, 0)
	complete(t, s, reportError("w", "b2", claim(t, s, claimOf("w", "b2", 2), 1), false), 1, 0)
	checkJob(t, s, job, core.JobCompleted, 2, 1)
	claim(t, s, claimOf("w", "b3", 2), 0)

	got := results(t, s, job)
	for i := range 2 {
		if got[i].Index != i || got[i].State != "COMPLETED" || got[i].ModelRevision != "r1" || got[i].Attempts != 1 ||
			!slices.Equal(got[i].Result.Vector, vectorFor(in[i])) {
			t.Fatalf("unexpected result %+v", got[i])
		}
	}
	if e := got[2].Result.Err; got[2].State != "FAILED" || e == nil || e.Code != "bad" || e.Message != "nul \x00 byte" {
		t.Fatalf("unexpected result %+v", got[2])
	}
	if page, err := s.Results(t.Context(), "c", job.ID, 0, 1); err != nil || len(page) != 1 || page[0].Index != 1 {
		t.Fatalf("page after 0: %+v, %v", page, err)
	}
	if n := testutil.ToFloat64(s.metrics.Items.WithLabelValues(model, "background", "ok")); n != 2 {
		t.Fatalf("%v ok items counted", n)
	}
	if n := testutil.ToFloat64(s.metrics.JobsFinished.WithLabelValues("COMPLETED")); n != 1 {
		t.Fatalf("%v finished jobs counted", n)
	}
}

func TestLabelsAndAllFailed(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(1)))
	r := report("w", "b1", claim(t, s, claimOf("w", "b1", 1), 1))
	r.Results[0].Vector, r.Results[0].Label, r.Results[0].Score = nil, "POSITIVE", 0.75
	complete(t, s, r, 1, 0)
	if got := results(t, s, job)[0].Result; got.Label != "POSITIVE" || got.Score != 0.75 || got.Vector != nil {
		t.Fatalf("unexpected result %+v", got)
	}

	job = create(t, s, newJob("c", inputs(2)))
	items := claim(t, s, claimOf("w", "b2", 2), 2)
	if err := s.FailBatch(t.Context(), "w", "b2", core.ItemError{Code: "unsupported"}); err != nil {
		t.Fatal(err)
	}
	if err := s.FailBatch(t.Context(), "w", "b2", core.ItemError{Code: "unsupported"}); err != nil {
		t.Fatal(err)
	}
	checkJob(t, s, job, core.JobFailed, 0, 2)
	complete(t, s, report("w", "b2", items), 0, 2)
	if n := testutil.ToFloat64(s.metrics.Items.WithLabelValues(model, "background", "stale")); n != 2 {
		t.Fatalf("%v stale items counted", n)
	}
	complete(t, s, core.BatchReport{WorkerID: "w", BatchID: "?", Results: []core.ItemResult{{ItemID: "req_1"}}}, 0, 1)
}

func TestClaimOrder(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	create(t, s, newJob("a", []string{"a0", "a1", "a2"}))
	create(t, s, newJob("b", []string{"b0", "b1"}))
	other := newJob("b", []string{"x"})
	other.Model = "other"
	create(t, s, other)
	for i, want := range [][]string{{"a0", "a1"}, {"a2", "b0"}, {"b1"}} {
		if got := texts(claim(t, s, claimOf("w", fmt.Sprint(i), 2), len(want))); !slices.Equal(got, want) {
			t.Fatalf("batch %d is %v, want %v", i, got, want)
		}
	}
}

func TestClaimLengthAwareAndTokenCap(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	create(t, s, newJob("c", []string{"50", "200", "52", "9", "49", "50b"}, 50, 200, 52, 9, 49, 50))
	c := claimOf("w", "b1", 4)
	c.LengthAware = true
	if got := texts(claim(t, s, c, 4)); !slices.Equal(got, []string{"50", "52", "49", "50b"}) {
		t.Fatalf("length-aware batch is %v", got)
	}
	// The oldest item goes even though it is over the cap, and then alone.
	c.BatchID, c.MaxTokens = "b2", 100
	if got := texts(claim(t, s, c, 1)); got[0] != "200" {
		t.Fatalf("batch is %v", got)
	}
	create(t, s, newJob("c", []string{"40", "50", "20"}, 40, 50, 20))
	c.BatchID, c.LengthAware = "b3", false
	if got := texts(claim(t, s, c, 3)); !slices.Equal(got, []string{"9", "40", "50"}) {
		t.Fatalf("capped batch is %v", got)
	}
}

func TestCreateIdempotent(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	n := newJob("c", inputs(50))
	n.IdempotencyKey = "key \xff"
	var created atomic.Int32
	ids := make([]string, 20)
	var wg sync.WaitGroup
	for i := range ids {
		wg.Go(func() {
			job, isNew, err := s.Create(t.Context(), n)
			if err != nil {
				t.Error(err)
			}
			if isNew {
				created.Add(1)
			}
			ids[i] = job.ID
		})
	}
	wg.Wait()
	if created.Load() != 1 || len(slices.Compact(ids)) != 1 {
		t.Fatalf("%d jobs created, ids %v", created.Load(), ids)
	}
	pending(t, s, 50)

	changed := n
	changed.Inputs = append(inputs(49), "other")
	if _, _, err := s.Create(t.Context(), changed); !errors.Is(err, core.ErrIdempotencyUsed) {
		t.Fatalf("reused key: %v", err)
	}
	n.ClientID = "d"
	create(t, s, n)
}

func TestQuotaRace(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	n := newJob("c", inputs(30))
	n.MaxActiveItems = 100
	var created, refused atomic.Int32
	var wg sync.WaitGroup
	for range 12 {
		wg.Go(func() {
			switch _, _, err := s.Create(t.Context(), n); {
			case err == nil:
				created.Add(1)
			case errors.Is(err, core.ErrQuotaExceeded):
				refused.Add(1)
			default:
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if created.Load() != 3 || refused.Load() != 9 {
		t.Fatalf("%d created, %d refused", created.Load(), refused.Load())
	}
	n.ClientID = "d"
	create(t, s, n)
	// Finished items no longer count.
	n.ClientID = "c"
	complete(t, s, report("w", "b", claim(t, s, claimOf("w", "b", 20), 20)), 20, 0)
	create(t, s, n)
}

func TestCompleteIsIdempotent(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(16)))
	r := report("w", "b1", claim(t, s, claimOf("w", "b1", 8), 8))
	complete(t, s, r, 8, 0)
	complete(t, s, r, 0, 8)
	checkJob(t, s, job, core.JobRunning, 8, 0)

	r = report("w", "b2", claim(t, s, claimOf("w", "b2", 8), 8))
	var accepted, stale atomic.Int32
	var wg sync.WaitGroup
	for range 10 {
		wg.Go(func() {
			a, st, err := s.CompleteBatch(t.Context(), r)
			if err != nil {
				t.Error(err)
			}
			accepted.Add(int32(a))
			stale.Add(int32(st))
		})
	}
	wg.Wait()
	if accepted.Load() != 8 || stale.Load() != 72 {
		t.Fatalf("%d accepted, %d stale", accepted.Load(), stale.Load())
	}
	checkJob(t, s, job, core.JobCompleted, 16, 0)
}

func TestMissingResultsAreRetried(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(3)))
	r := report("w", "b1", claim(t, s, claimOf("w", "b1", 3), 3))
	r.Results = r.Results[:2]
	r.Results[1].Vector = nil
	complete(t, s, r, 2, 0)
	checkJob(t, s, job, core.JobRunning, 1, 0)
	pending(t, s, 0)
	run(t, s)
	eventually(t, "the retries", func() bool { return s.Backlog(model).Pending == 2 })
}

func TestLateCompletionAfterReassignment(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(4)))
	c := claimOf("w1", "b1", 4)
	c.Lease = time.Millisecond
	late := report("w1", "b1", claim(t, s, c, 4))
	for i := range late.Results {
		late.Results[i].Vector = []float32{-1}
	}
	time.Sleep(5 * time.Millisecond)
	if err := s.reap(t.Context()); err != nil {
		t.Fatal(err)
	}
	pending(t, s, 4)
	complete(t, s, late, 0, 4)
	second := claim(t, s, claimOf("w2", "b2", 4), 4)
	if second[0].Attempts != 2 {
		t.Fatalf("attempt %d, want 2", second[0].Attempts)
	}
	complete(t, s, late, 0, 4)
	stolen := late
	stolen.BatchID = "b2" // right batch, wrong worker
	complete(t, s, stolen, 0, 4)
	complete(t, s, report("w2", "b2", second), 4, 0)
	complete(t, s, late, 0, 4)
	for i, r := range results(t, s, job) {
		if !slices.Equal(r.Result.Vector, vectorFor(inputs(4)[i])) {
			t.Fatalf("result %d was overwritten: %v", i, r.Result.Vector)
		}
	}
	if n := testutil.ToFloat64(s.metrics.Retries.WithLabelValues(model, "background", "lease_expired")); n != 4 {
		t.Fatalf("%v retries counted", n)
	}
}

func TestCompletionAfterExpiryWithoutReassignment(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(2)))
	c := claimOf("w", "b", 2)
	c.Lease = time.Millisecond
	r := report("w", "b", claim(t, s, c, 2))
	time.Sleep(5 * time.Millisecond)
	complete(t, s, r, 2, 0)
	checkJob(t, s, job, core.JobCompleted, 2, 0)
}

func TestRetryBackoffAndExhaustion(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	run(t, s)
	job := create(t, s, newJob("c", inputs(1)))
	<-s.Changed()
	for attempt := 1; attempt <= 3; attempt++ {
		items := claim(t, s, claimOf("w", fmt.Sprint(attempt), 1), 1)
		if items[0].Attempts != attempt {
			t.Fatalf("attempt %d, want %d", items[0].Attempts, attempt)
		}
		failedAt := time.Now()
		complete(t, s, reportError("w", fmt.Sprint(attempt), items, true), 1, 0)
		if attempt == 3 {
			break
		}
		if got := results(t, s, job)[0]; got.State != "QUEUED" || got.Result != nil {
			t.Fatalf("unexpected state %+v", got)
		}
		select {
		case <-s.Changed():
		case <-time.After(5 * time.Second):
			t.Fatal("Changed did not fire when the retry became due")
		}
		pending(t, s, 1)
		if waited, want := time.Since(failedAt), 40*time.Millisecond<<(attempt-1); waited < want {
			t.Fatalf("retry %d after %v, want at least %v", attempt, waited, want)
		}
	}
	checkJob(t, s, job, core.JobFailed, 0, 1)
	if got := results(t, s, job)[0]; got.State != "FAILED" || got.Attempts != 3 || got.Result.Err.Code != "bad" {
		t.Fatalf("unexpected result %+v", got)
	}
	if n := testutil.ToFloat64(s.metrics.Retries.WithLabelValues(model, "background", "error")); n != 2 {
		t.Fatalf("%v retries counted", n)
	}
}

// One input kills every worker that runs it. Its batchmates must survive.
func TestPoisonIsolation(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	in := inputs(8)
	in[2] = "poison"
	job := create(t, s, newJob("c", in))
	for n := 0; ; n++ {
		worker := fmt.Sprint("w", n)
		items, err := s.ClaimBatch(t.Context(), claimOf(worker, worker, 8))
		if err != nil {
			t.Fatal(err)
		}
		if len(items) == 0 {
			break
		}
		if slices.Contains(texts(items), "poison") {
			if err := s.ReleaseWorker(t.Context(), worker); err != nil {
				t.Fatal(err)
			}
			continue
		}
		complete(t, s, report(worker, worker, items), len(items), 0)
	}
	checkJob(t, s, job, core.JobCompleted, 7, 1)
	if got := results(t, s, job)[2]; got.Result.Err == nil || got.Result.Err.Code != "worker_lost" || got.Attempts != 3 {
		t.Fatalf("unexpected result %+v", got)
	}
}

func TestRenewLease(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	create(t, s, newJob("c", inputs(2)))
	claim(t, s, claimOf("w", "b", 2), 2)
	leaseLength := func() (d time.Duration) {
		if err := s.pool.QueryRow(t.Context(),
			`SELECT max(lease_until - claimed_at) FROM job_items WHERE batch_id = 'b'`).Scan(&d); err != nil {
			t.Fatal(err)
		}
		return d
	}
	exec(t, s, `UPDATE job_items SET lease_until = now()`)
	if err := s.RenewLease(t.Context(), "w", "b", 10*time.Second); err != nil {
		t.Fatal(err)
	}
	if d := leaseLength(); d < 10*time.Second || d > 20*time.Second {
		t.Fatalf("lease lasts %v", d)
	}
	if err := s.RenewLease(t.Context(), "w", "b", time.Hour); err != nil {
		t.Fatal(err)
	}
	if d := leaseLength(); d != time.Minute {
		t.Fatalf("lease lasts %v, want max_batch_ms", d)
	}
	for _, who := range [][2]string{{"w", "nope"}, {"other", "b"}} {
		if err := s.RenewLease(t.Context(), who[0], who[1], time.Second); !errors.Is(err, core.ErrNotFound) {
			t.Fatalf("renewing %v: %v", who, err)
		}
	}
}

func TestCancel(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("c", inputs(10)))
	complete(t, s, report("w", "b1", claim(t, s, claimOf("w", "b1", 2), 2)), 2, 0)
	complete(t, s, reportError("w", "b2", claim(t, s, claimOf("w", "b2", 2), 2), true), 2, 0) // in backoff
	running := claim(t, s, claimOf("w", "b3", 2), 2)
	pending(t, s, 4)
	for range 2 {
		j, err := s.Cancel(t.Context(), "c", job.ID)
		if err != nil || j.State != core.JobCancelled || j.FinishedAt == nil || j.Completed != 2 {
			t.Fatalf("Cancel = %+v, %v", j, err)
		}
	}
	pending(t, s, 0)
	complete(t, s, report("w", "b3", running), 0, 2)
	checkJob(t, s, job, core.JobCancelled, 2, 0)
	time.Sleep(50 * time.Millisecond)
	if err := s.promote(t.Context()); err != nil {
		t.Fatal(err)
	}
	claim(t, s, claimOf("w", "b4", 10), 0)

	job = create(t, s, newJob("c", inputs(1)))
	complete(t, s, report("w", "b5", claim(t, s, claimOf("w", "b5", 1), 1)), 1, 0)
	if _, err := s.Cancel(t.Context(), "c", job.ID); !errors.Is(err, core.ErrJobFinished) {
		t.Fatalf("cancelling a finished job: %v", err)
	}
}

func TestCancelRacingComplete(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	for i := range 20 {
		job := create(t, s, newJob("c", inputs(8)))
		batch := fmt.Sprint("b", i)
		r := report("w", batch, claim(t, s, claimOf("w", batch, 8), 8))
		var accepted int
		var completeErr, cancelErr error
		var wg sync.WaitGroup
		wg.Go(func() { accepted, _, completeErr = s.CompleteBatch(t.Context(), r) })
		wg.Go(func() { _, cancelErr = s.Cancel(t.Context(), "c", job.ID) })
		wg.Wait()
		if completeErr != nil {
			t.Fatal(completeErr)
		}
		switch {
		case cancelErr == nil && accepted == 0:
			checkJob(t, s, job, core.JobCancelled, 0, 0)
		case errors.Is(cancelErr, core.ErrJobFinished) && accepted == 8:
			checkJob(t, s, job, core.JobCompleted, 8, 0)
		default:
			t.Fatalf("accepted %d, cancel error %v", accepted, cancelErr)
		}
	}
}

func TestReopen(t *testing.T) {
	t.Parallel()
	dbURL := testURL(t)
	cfg := testConfig()
	s := open(t, dbURL, cfg)
	job := create(t, s, newJob("c", inputs(10)))
	c := claimOf("w", "b1", 4)
	c.Lease = time.Millisecond // it runs out while the store is down
	running := claim(t, s, c, 4)
	complete(t, s, reportError("w", "b2", claim(t, s, claimOf("w", "b2", 1), 1), true), 1, 0)
	s.Close()

	s = open(t, dbURL, cfg)
	if b := s.Backlog(model); b.Pending != 5 || !b.HeadArrived.Equal(job.CreatedAt) {
		t.Fatalf("backlog after reopening: %+v", b)
	}
	run(t, s)
	eventually(t, "the delayed retry", func() bool { return s.Backlog(model).Pending == 6 })
	complete(t, s, report("w", "b1", running), 4, 0)
	complete(t, s, report("w", "b3", claim(t, s, claimOf("w", "b3", 10), 6)), 6, 0)
	checkJob(t, s, job, core.JobCompleted, 10, 0)
}

func TestClientIsolation(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	job := create(t, s, newJob("a", inputs(1)))
	for _, who := range [][2]string{{"b", job.ID}, {"a", "job_unknown"}, {"a", "job_\x00"}} {
		_, getErr := s.Get(t.Context(), who[0], who[1])
		_, resultsErr := s.Results(t.Context(), who[0], who[1], -1, 10)
		_, cancelErr := s.Cancel(t.Context(), who[0], who[1])
		for _, err := range []error{getErr, resultsErr, cancelErr} {
			if !errors.Is(err, core.ErrNotFound) {
				t.Fatalf("%q: %v", who, err)
			}
		}
	}
	checkJob(t, s, job, core.JobQueued, 0, 0)
}

// The backlog heals when the database changes behind the store's back.
func TestReconcile(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	create(t, s, newJob("c", inputs(5)))
	s.backlog.replace(nil)
	pending(t, s, 0)
	<-s.Changed()
	s.dirty.Store(true)
	run(t, s)
	select {
	case <-s.Changed():
	case <-time.After(5 * time.Second):
		t.Fatal("Changed did not fire")
	}
	pending(t, s, 5)
}

func TestDeadlocksAreRetried(t *testing.T) {
	t.Parallel()
	s := newStore(t)
	for _, c := range []struct{ failures, tries int }{{2, 3}, {100, maxTxTries}} {
		tries := 0
		err := s.inTx(t.Context(), func(pgx.Tx, *effects) error {
			if tries++; tries <= c.failures {
				return &pgconn.PgError{Code: "40P01"}
			}
			return nil
		})
		if tries != c.tries || (err != nil) != (c.failures >= maxTxTries) {
			t.Fatalf("%d failures: %d tries, %v", c.failures, tries, err)
		}
	}
}

func TestStress(t *testing.T) {
	t.Parallel()
	const clients, workers = 4, 16
	cfg := testConfig()
	cfg.Leases.RetryBackoffMS = 5
	s := open(t, testURL(t), cfg)
	run(t, s)
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()

	var mu sync.Mutex
	all := map[core.Job][]string{}
	var submitted, stopped sync.WaitGroup
	for c := range clients {
		submitted.Go(func() {
			for n := range 8 {
				size := 50 + rand.IntN(400)
				in, tokens := make([]string, size), make([]int, size)
				for i := range in {
					in[i] = fmt.Sprintf("client %d job %d item %d", c, n, i)
					tokens[i] = 1 + rand.IntN(250)
				}
				job, _, err := s.Create(ctx, newJob(fmt.Sprint("c", c), in, tokens...))
				if err != nil {
					t.Error(err)
					return
				}
				mu.Lock()
				all[job] = in
				mu.Unlock()
				if n%4 == 3 {
					time.Sleep(rand.N(150 * time.Millisecond))
					if _, err := s.Cancel(ctx, job.ClientID, job.ID); err != nil && !errors.Is(err, core.ErrJobFinished) {
						t.Error(err)
					}
				}
				time.Sleep(rand.N(200 * time.Millisecond))
			}
		})
	}

	workCtx, stopWork := context.WithCancel(ctx)
	defer stopWork()
	// Reconcile all the time during submission, then leave the backlog to the
	// journal and the changes applied since: it must still end at zero.
	var submitting atomic.Bool
	submitting.Store(true)
	stopped.Go(func() {
		for submitting.Load() {
			if err := s.reconcile(ctx); err != nil {
				t.Error(err)
			}
			time.Sleep(3 * time.Millisecond)
		}
	})
	var batch atomic.Int64
	for w := range workers {
		stopped.Go(func() {
			for workCtx.Err() == nil {
				worker, id := fmt.Sprint("w", w), fmt.Sprint("b", batch.Add(1))
				items, err := s.ClaimBatch(ctx, core.BackgroundClaim{BatchID: id, WorkerID: worker, Model: model,
					MaxItems: 16, MaxTokens: 2000, LengthAware: w%2 == 0, Lease: 60 * time.Millisecond})
				if err != nil {
					t.Error(err)
					return
				}
				if len(items) == 0 {
					time.Sleep(5 * time.Millisecond)
					continue
				}
				r := report(worker, id, items)
				err = nil
				switch p := rand.IntN(100); {
				case p < 5: // vanish; the reaper takes over
				case p < 10: // finish long after the lease has run out
					time.Sleep(120 * time.Millisecond)
					_, _, err = s.CompleteBatch(ctx, r)
				case p < 15:
					err = s.FailBatch(ctx, worker, id, core.ItemError{Code: "oom", Retryable: true})
				case p < 20:
					err = s.ReleaseWorker(ctx, worker)
				case p < 30:
					r.Results[0] = core.ItemResult{ItemID: items[0].ID, Err: &core.ItemError{Code: "bad", Retryable: p < 25}}
					_, _, err = s.CompleteBatch(ctx, r)
				case p < 50:
					var twice sync.WaitGroup
					for range 2 {
						twice.Go(func() {
							if _, _, err := s.CompleteBatch(ctx, r); err != nil {
								t.Error(err)
							}
						})
					}
					twice.Wait()
				case p < 60:
					if err = s.RenewLease(ctx, worker, id, 60*time.Millisecond); errors.Is(err, core.ErrNotFound) {
						err = nil
					}
					_, _, complErr := s.CompleteBatch(ctx, r)
					err = errors.Join(err, complErr)
				default:
					_, _, err = s.CompleteBatch(ctx, r)
				}
				if err != nil {
					t.Error(err)
				}
			}
		})
	}
	submitted.Wait()
	submitting.Store(false)
	for open := 1; open > 0; time.Sleep(20 * time.Millisecond) {
		if err := s.pool.QueryRow(ctx, `SELECT count(*) FROM jobs WHERE finished_at IS NULL`).Scan(&open); err != nil {
			t.Fatal(err)
		}
	}
	stopWork()
	stopped.Wait()

	pending(t, s, 0)
	states := map[string]int{}
	for job := range all {
		j, err := s.Get(ctx, job.ClientID, job.ID)
		if err != nil {
			t.Fatal(err)
		}
		count := map[string]int{}
		rows, _ := s.pool.Query(ctx, `SELECT convert_from(input, 'UTF8') FROM job_items
			WHERE job_seq = (SELECT seq FROM jobs WHERE id = $1) ORDER BY idx`, job.ID)
		stored, err := pgx.CollectRows(rows, pgx.RowTo[string])
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(stored, all[job]) {
			t.Fatalf("job %s does not hold the inputs it was given", job.ID)
		}
		for i, r := range results(t, s, job) {
			input := stored[i]
			count[r.State]++
			switch r.State {
			case "COMPLETED":
				if !slices.Equal(r.Result.Vector, vectorFor(input)) {
					t.Fatalf("result of %q belongs to another input", input)
				}
			case "FAILED":
				if r.Result == nil || r.Result.Err == nil {
					t.Fatalf("failed item without an error: %+v", r)
				}
			case "CANCELLED":
				if r.Result != nil {
					t.Fatalf("cancelled item with a result: %+v", r)
				}
			default:
				t.Fatalf("item left in state %s", r.State)
			}
		}
		if j.Completed != count["COMPLETED"] || j.Failed != count["FAILED"] ||
			j.Completed+j.Failed+count["CANCELLED"] != j.Total {
			t.Fatalf("job %+v has items %v", j, count)
		}
		states[string(j.State)]++
		for state, n := range count {
			states["items "+state] += n
		}
	}
	// The primary key allows one result per item; this checks none is missing or extra.
	var mismatched int
	if err := s.pool.QueryRow(ctx, `SELECT count(*) FROM job_items i FULL JOIN results r USING (job_seq, idx)
		WHERE (r.job_seq IS NOT NULL) IS DISTINCT FROM (i.state IN ('COMPLETED', 'FAILED'))`).Scan(&mismatched); err != nil {
		t.Fatal(err)
	}
	if mismatched != 0 {
		t.Fatalf("%d items disagree with the results table", mismatched)
	}
	t.Logf("%d batches, %v", batch.Load(), states)
}
