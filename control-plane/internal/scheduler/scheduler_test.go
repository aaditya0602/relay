package scheduler

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
)

func bubble(t *testing.T, name string, edit func(*config.Config), f func(t *testing.T, e *env)) {
	t.Run(name, func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) { f(t, start(t, edit)) })
	})
}

func TestReadiness(t *testing.T) {
	waited := func(e *env, want time.Duration, f func()) {
		e.t.Helper()
		began := time.Now()
		f()
		if got := time.Since(began); got != want {
			e.t.Errorf("dispatched after %v, want %v", got, want)
		}
	}
	bubble(t, "full batch goes at once", nil, func(t *testing.T, e *env) {
		e.submitN(5)
		waited(e, 0, func() {
			if b := e.claim("w"); len(b.Items) != 4 {
				t.Errorf("batch of %d", len(b.Items))
			}
		})
	})
	bubble(t, "partial batch waits for max wait", nil, func(t *testing.T, e *env) {
		e.submitN(1)
		time.Sleep(3 * ms)
		e.submitN(1)
		waited(e, 7*ms, func() {
			if b := e.claim("w"); len(b.Items) != 2 {
				t.Errorf("batch of %d", len(b.Items))
			}
		})
	})
	bubble(t, "parked worker wakes when the batch fills", nil, func(t *testing.T, e *env) {
		go func() {
			time.Sleep(5 * ms)
			e.submitN(1)
			time.Sleep(2 * ms)
			e.submitN(3)
		}()
		waited(e, 7*ms, func() { e.claim("w") })
	})
	bubble(t, "deadline shortens the wait", nil, func(t *testing.T, e *env) {
		e.submitN(1)
		b := e.claim("w")
		time.Sleep(100 * ms) // becomes the execution estimate
		e.complete(report(b))
		if got := e.predict(10); got < 100*ms || got > 150*ms {
			t.Fatalf("predicted %v", got)
		}
		e.submit(model, 10, e.predict(10)+50*ms+4*ms) // 50 is the margin
		waited(e, 4*ms, func() { e.claim("w") })
	})
	bubble(t, "background needs no company", nil, func(t *testing.T, e *env) {
		go func() {
			time.Sleep(5 * ms)
			e.store.addJob(model, 1, 10)
		}()
		waited(e, 5*ms, func() {
			if b := e.claim("w"); b.Class != core.Background {
				t.Error("not background")
			}
		})
	})
}

func TestExpiredItemsAreNotDispatched(t *testing.T) {
	for _, p := range []string{"fifo", "priority", "weighted", "deadline"} {
		bubble(t, p, policy(p), func(t *testing.T, e *env) {
			_, short := e.submit(model, 10, 20*ms)
			keep, _ := e.submit(model, 10, time.Minute)
			time.Sleep(20 * ms)
			synctest.Wait()
			if o := e.outcome(short); o.Err != core.ErrDeadline {
				t.Errorf("outcome %+v", o)
			}
			e.wantIDs(e.claim("w"), keep)
			if n := testutil.ToFloat64(e.m.Expired.WithLabelValues(model)); n != 1 {
				t.Errorf("relay_expired_total is %v", n)
			}
		})
	}
	bubble(t, "deadline during execution", nil, func(t *testing.T, e *env) {
		_, ch := e.submit(model, 10, 100*ms)
		b := e.claim("w")
		time.Sleep(200 * ms)
		if o := e.outcome(ch); o.Err != core.ErrDeadline {
			t.Errorf("outcome %+v", o)
		}
		if accepted, stale := e.complete(report(b)); accepted != 0 || stale != 1 {
			t.Errorf("accepted %d stale %d", accepted, stale)
		}
		e.empty()
	})
	// The caller's own timer may fire first; the item still counts as expired.
	bubble(t, "abandoned at the deadline", nil, func(t *testing.T, e *env) {
		e.stop()
		synctest.Wait()
		e.s.stopping = false // no Run loop, so only Abandon notices
		id, _ := e.submit(model, 10, 20*ms)
		time.Sleep(20 * ms)
		e.s.Abandon(id)
		if n := testutil.ToFloat64(e.m.Expired.WithLabelValues(model)); n != 1 {
			t.Errorf("relay_expired_total is %v", n)
		}
		e.empty()
	})
}

// drain runs one worker for n batches of 10 ms each and returns their classes.
func (e *env) drain(n int, models ...string) string {
	e.t.Helper()
	var order strings.Builder
	for range n {
		b := e.claim("w", models...)
		order.WriteString(b.Class.String()[:1])
		time.Sleep(10 * ms)
		e.complete(report(b))
	}
	return order.String()
}

func TestPolicyOrder(t *testing.T) {
	// Interactive, background, interactive, 1 ms apart; a full batch each.
	arrivals := func(e *env) {
		e.submitN(4)
		time.Sleep(ms)
		e.store.addJob(model, 8, 10)
		time.Sleep(ms)
		e.submitN(8)
	}
	for p, want := range map[string]string{"fifo": "ibbii", "priority": "iiibb", "weighted": "ibiib", "deadline": "iiibb"} {
		bubble(t, p, policy(p), func(t *testing.T, e *env) {
			arrivals(e)
			if got := e.drain(5); got != want {
				t.Errorf("order %s, want %s", got, want)
			}
		})
	}
	bubble(t, "deadline orders items", policy("deadline"), func(t *testing.T, e *env) {
		var id [6]string
		for i, ttl := range []int{900, 300, 800, 200, 700, 100} {
			id[i], _ = e.submit(model, 10, time.Duration(ttl)*ms)
		}
		e.wantIDs(e.claim("w"), id[5], id[3], id[1], id[4])
	})
	bubble(t, "priority holds a worker for a forming batch", policy("priority"), func(t *testing.T, e *env) {
		e.store.addJob(model, 4, 10)
		synctest.Wait()
		e.submitN(1)
		if got := e.drain(2); got != "ib" {
			t.Errorf("order %s", got)
		}
	})
	bubble(t, "worker is offered only its models", policy("priority"), func(t *testing.T, e *env) {
		e.submitN(4)
		_, _ = e.submit(other, 10, time.Minute)
		if b := e.claim("w", other, "unconfigured"); b.Model != other {
			t.Errorf("got %s", b.Model)
		}
	})
}

// predict is the time worker w is expected to need for a batch, with an
// allowance for the usual error.
func (e *env) predict(tokens int) time.Duration {
	return e.s.queues[model].estimate("w").cautious(tokens)
}

// teach gives a worker a history of needing perToken seconds per token.
func (e *env) teach(worker string, perToken float64) {
	q := e.s.queues[model]
	q.fits[worker] = &fit{}
	for _, f := range []*fit{q.fits[worker], &q.pooled} {
		learn(f, 20, func(i int) int { return []int{10, 40, 100, 400}[i%4] }, func(n int) float64 { return perToken * float64(n) })
		f.updated = time.Now()
	}
}

func TestHopelessItems(t *testing.T) {
	bubble(t, "answered at once", nil, func(t *testing.T, e *env) {
		e.teach("w", 0.01)
		_, hopeless := e.submit(model, 100, 900*ms) // needs 1 s
		id, _ := e.submit(model, 100, 1500*ms)
		e.wantIDs(e.claim("w"), id)
		if o := e.outcome(hopeless); o.Err != core.ErrDeadline {
			t.Errorf("outcome %+v", o)
		}
		if n := testutil.ToFloat64(e.m.Expired.WithLabelValues(model)); n != 1 {
			t.Errorf("relay_expired_total is %v", n)
		}
	})
	bubble(t, "left to a faster worker", nil, func(t *testing.T, e *env) {
		e.teach("slow", 0.01)
		e.teach("fast", 0.001)
		var slow, fast *core.Batch
		var wg sync.WaitGroup
		wg.Go(func() { slow = e.poll(500*ms, "slow") })
		synctest.Wait()
		wg.Go(func() { fast = e.poll(500*ms, "fast") })
		synctest.Wait()
		e.submit(model, 100, 700*ms)
		wg.Wait()
		if slow != nil || fast == nil {
			t.Errorf("slow worker got %v, fast worker got %v", slow, fast)
		}
	})
	bubble(t, "a wrong estimate is tested and corrected", nil, func(t *testing.T, e *env) {
		e.teach("w", 10) // ten thousand times too much
		served := 0
		var wg sync.WaitGroup
		wg.Go(func() {
			for began := time.Now(); time.Since(began) < 30*time.Second; {
				if b := e.poll(time.Second, "w"); b != nil {
					time.Sleep(20 * ms)
					e.complete(report(b))
					served += len(b.Items)
				}
			}
		})
		for range 300 {
			e.submit(model, 20, time.Second)
			time.Sleep(100 * ms)
		}
		wg.Wait()
		// The first attempt comes after the longest pause, 10 s.
		if served < 150 {
			t.Errorf("%d of 300 served", served)
		}
	})
	bubble(t, "tests are rare while the estimate holds", nil, func(t *testing.T, e *env) {
		e.teach("w", 0.01)
		busy, began := time.Duration(0), time.Now()
		var wg sync.WaitGroup
		wg.Go(func() {
			for time.Since(began) < 60*time.Second {
				if b := e.poll(time.Second, "w"); b != nil {
					time.Sleep(time.Second)
					busy += time.Second
					e.complete(report(b))
				}
			}
		})
		for range 600 {
			e.submit(model, 100, 500*ms)
			time.Sleep(100 * ms)
		}
		wg.Wait()
		if share := busy.Seconds() / time.Since(began).Seconds(); share < 0.05 || share > 0.25 {
			t.Errorf("%.2f of the time went to hopeless items", share)
		}
	})
	bubble(t, "history goes with the worker", nil, func(t *testing.T, e *env) {
		e.teach("w", 0.01)
		e.s.ReleaseWorker(t.Context(), "w")
		if len(e.s.queues[model].fits) != 0 {
			t.Error("history kept")
		}
	})
}

func TestMaxBatchTokens(t *testing.T) {
	bubble(t, "", func(c *config.Config) { c.Batching.MaxBatchTokens = 100 }, func(t *testing.T, e *env) {
		for range 3 {
			e.submit(model, 50, time.Minute)
		}
		began := time.Now()
		if b := e.claim("w"); len(b.Items) != 2 || time.Since(began) != 0 {
			t.Errorf("batch of %d after %v", len(b.Items), time.Since(began))
		}
	})
}

func TestDeadlineSlack(t *testing.T) {
	bubble(t, "", policy("deadline"), func(t *testing.T, e *env) {
		e.store.addJob(model, 4, 10)
		b := e.claim("w")
		time.Sleep(200 * ms) // background batches now take 200 ms
		e.complete(report(b))

		e.store.addJob(model, 8, 10)
		synctest.Wait()
		enough := e.predict(4*10) + 50*ms + e.predict(10)
		_, ch := e.submit(model, 10, enough+ms)
		if b := e.claim("w"); b.Class != core.Background {
			t.Fatal("background was held back although there was slack")
		} else {
			time.Sleep(200 * ms)
			e.complete(report(b))
		}
		b = e.claim("w")
		if b.Class != core.Interactive {
			t.Fatal("interactive did not go next")
		}
		time.Sleep(50 * ms)
		e.complete(report(b))
		if o := e.outcome(ch); o.Err != nil {
			t.Fatal(o.Err)
		}
		enough = e.predict(4*10) + 50*ms + e.predict(10)
		e.submit(model, 10, enough-ms)
		if b := e.claim("w"); b.Class != core.Interactive {
			t.Error("background started without enough slack")
		}
	})
}

// share keeps both classes backlogged for n batches and returns interactive
// work done per unit of background work, in batches and in padded tokens.
func share(e *env, n, workers int, interactiveTokens, backgroundTokens func() int, inflate float64) (batches, tokens float64) {
	var count, sum [2]float64
	var mu sync.Mutex
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() {
			for range n / workers {
				mu.Lock()
				for e.waiting(model) < 40 {
					e.submit(model, interactiveTokens(), time.Hour)
				}
				for e.store.Backlog(model).Pending < 40 {
					e.store.addJob(model, 1, backgroundTokens())
				}
				mu.Unlock()
				b := e.claim(fmt.Sprint("w", i))
				r := report(b)
				if b.Class == core.Background {
					r.PaddedTokens = int(float64(r.PaddedTokens) * inflate) // the estimate was wrong
				}
				time.Sleep(time.Duration(r.PaddedTokens) * 10 * time.Microsecond)
				e.complete(r)
				mu.Lock()
				count[b.Class]++
				sum[b.Class] += float64(r.PaddedTokens)
				mu.Unlock()
			}
		})
	}
	wg.Wait()
	return count[0] / count[1], sum[0] / sum[1]
}

func (e *env) waiting(name string) int {
	e.s.mu.Lock()
	defer e.s.mu.Unlock()
	return len(e.s.queues[name].items)
}

func TestWeightedShares(t *testing.T) {
	within := func(t *testing.T, what string, got, want, tolerance float64) {
		t.Helper()
		t.Logf("%s: %.3f", what, got)
		if math.Abs(got-want) > tolerance*want {
			t.Errorf("%s is %.3f, want %.3f", what, got, want)
		}
	}
	rng := rand.New(rand.NewSource(3))
	fixed := func(n int) func() int { return func() int { return n } }
	random := func(n int) func() int { return func() int { return 1 + rng.Intn(n) } }
	unit := func(u string) func(*config.Config) {
		return func(c *config.Config) {
			c.Scheduler.CostUnit = u
			c.Limits.MaxTimeoutMS = 3600_000
		}
	}
	bubble(t, "batches", unit("batches"), func(t *testing.T, e *env) {
		got, _ := share(e, 400, 1, fixed(10), fixed(200), 1)
		within(t, "interactive batches per background batch", got, 3, 0.01)
	})
	bubble(t, "tokens", unit("tokens"), func(t *testing.T, e *env) {
		_, got := share(e, 3000, 1, random(60), random(250), 1)
		within(t, "interactive tokens per background token", got, 3, 0.02)
	})
	bubble(t, "tokens with estimates twice too high", unit("tokens"), func(t *testing.T, e *env) {
		_, got := share(e, 3000, 1, random(60), random(250), 0.5)
		within(t, "interactive tokens per background token", got, 3, 0.02)
	})
	bubble(t, "tokens with estimates twice too low and four workers", unit("tokens"), func(t *testing.T, e *env) {
		_, got := share(e, 3000, 4, random(60), random(250), 2)
		within(t, "interactive tokens per background token", got, 3, 0.02)
	})
	// Two active models share the interactive weight, they do not double it.
	bubble(t, "two models", unit("batches"), func(t *testing.T, e *env) {
		count := map[string]float64{}
		for range 800 {
			for _, name := range []string{model, other} {
				for e.waiting(name) < 4 {
					e.submit(name, 10, time.Hour)
				}
			}
			if e.store.Backlog(model).Pending < 4 {
				e.store.addJob(model, 4, 10)
			}
			b := e.claim("w", model, other)
			count[b.Class.String()]++
			count[b.Class.String()+b.Model]++
			e.complete(report(b))
		}
		within(t, "interactive batches per background batch", count["interactive"]/count["background"], 3, 0.02)
		within(t, "interactive split between models", count["interactive"+model]/count["interactive"+other], 1, 0.02)
	})
}

func TestIdleFlowBanksNoCredit(t *testing.T) {
	batches := func(c *config.Config) { c.Scheduler.CostUnit = "batches" }
	// A quarter of the next batches are background, give or take the one at the edge.
	fair := func(t *testing.T, order string) {
		t.Helper()
		if n := strings.Count(order, "b"); n < len(order)/4-1 || n > len(order)/4+1 {
			t.Errorf("%d of %d batches are background: %s", n, len(order), order)
		}
	}
	bubble(t, "background returns", batches, func(t *testing.T, e *env) {
		e.submitN(400)
		e.drain(100)
		e.submitN(160)
		e.store.addJob(model, 160, 10)
		fair(t, e.drain(40))
	})
	bubble(t, "interactive returns", batches, func(t *testing.T, e *env) {
		e.store.addJob(model, 400, 10)
		e.drain(100)
		e.store.addJob(model, 160, 10)
		e.submitN(160)
		fair(t, e.drain(40))
	})
	// A correction to a batch from before the pause must not turn into credit.
	bubble(t, "late correction", func(c *config.Config) { c.Batching.MaxQueueSize = 5000 }, func(t *testing.T, e *env) {
		e.store.addJob(model, 4, 200)
		slow := e.claim("slow")
		e.submitN(2000)
		e.drain(500)
		e.store.addJob(model, 400, 10)
		e.submitN(400)
		e.drain(1)
		r := report(slow)
		r.PaddedTokens = 1
		e.complete(r)
		fair(t, e.drain(40))
	})
}

func TestStarvation(t *testing.T) {
	for p, starves := range map[string]bool{"priority": true, "weighted": false} {
		bubble(t, p, policy(p), func(t *testing.T, e *env) {
			e.store.addJob(model, 400, 10)
			var got strings.Builder
			for range 100 {
				e.submitN(4 - min(4, e.waiting(model)))
				got.WriteString(e.drain(1))
			}
			if n := strings.Count(got.String(), "b"); (n == 0) != starves {
				t.Errorf("%d of 100 batches were background", n)
			}
		})
	}
}

func TestLimits(t *testing.T) {
	submit := func(e *env, id, client string) error {
		_, err := e.s.Submit(core.Item{ID: id, ClientID: client, Model: model, Arrived: time.Now(), Deadline: time.Now().Add(time.Second)})
		return err
	}
	bubble(t, "quota", func(c *config.Config) {
		c.Clients = map[string]config.Quota{"small": {MaxQueued: 2}}
	}, func(t *testing.T, e *env) {
		for i, want := range []error{nil, nil, core.ErrQuotaExceeded} {
			if err := submit(e, fmt.Sprint(i), "small"); err != want {
				t.Errorf("submission %d: %v", i, err)
			}
		}
		if err := submit(e, "x", "big"); err != nil {
			t.Error(err)
		}
		e.claim("w") // running items no longer count as waiting
		if err := submit(e, "y", "small"); err != nil {
			t.Error(err)
		}
		e.s.Abandon("y")
		if n := e.s.queued["small"]; n != 0 {
			t.Errorf("%d still counted", n)
		}
	})
	bubble(t, "queue size is per model", func(c *config.Config) { c.Batching.MaxQueueSize = 3 }, func(t *testing.T, e *env) {
		e.submitN(3)
		if err := submit(e, "x", "c"); err != core.ErrQueueFull {
			t.Error(err)
		}
		e.submit(other, 1, time.Second)
	})
	bubble(t, "bad items", nil, func(t *testing.T, e *env) {
		if _, err := e.s.Submit(core.Item{ID: "x", Model: "nope"}); err != core.ErrNotFound {
			t.Error(err)
		}
		if err := errors.Join(submit(e, "x", "c")); err != nil {
			t.Error(err)
		}
		if err := submit(e, "x", "c"); err == nil {
			t.Error("the same id was queued twice")
		}
	})
	bubble(t, "background claim", func(c *config.Config) {
		c.Batching.BackgroundMaxTokens = 100
		c.Batching.LengthAware = true
	}, func(t *testing.T, e *env) {
		e.store.addJob(model, 10, 40)
		if b := e.claim("w"); len(b.Items) != 2 {
			t.Errorf("batch of %d", len(b.Items))
		}
		got := e.store.claims[0]
		got.BatchID = ""
		if want := (core.BackgroundClaim{WorkerID: "w", Model: model, MaxItems: 4, MaxTokens: 100, LengthAware: true, Lease: 10 * time.Second}); got != want {
			t.Errorf("claimed with %+v", got)
		}
	})
	bubble(t, "reserved workers", func(c *config.Config) { c.Scheduler.ReservedWorkers = 2 }, func(t *testing.T, e *env) {
		e.live = 4
		e.store.addJob(model, 100, 10)
		first := e.claim("w1")
		e.claim("w2")
		if b := e.poll(time.Second, "w3"); b != nil {
			t.Error("a third background batch ran with two of four workers reserved")
		}
		go func() {
			time.Sleep(ms)
			e.complete(report(first))
		}()
		began := time.Now()
		e.claim("w3")
		if time.Since(began) != ms {
			t.Errorf("woke after %v", time.Since(began))
		}
		e.live = 1 // never below one
		e.s.ReleaseWorker(t.Context(), "w2")
		e.s.ReleaseWorker(t.Context(), "w3")
		e.claim("w4")
	})
}

func TestRetries(t *testing.T) {
	bubble(t, "lease expiry returns items to the front", nil, func(t *testing.T, e *env) {
		out := e.submitN(4)
		first := e.claim("w1")
		time.Sleep(time.Second)
		e.submitN(4)
		began := time.Now()
		e.claim("w3")
		second := e.claim("w2")
		if got := time.Since(began); got != 9*time.Second {
			t.Errorf("reassigned after %v", got)
		}
		e.wantIDs(second, ids(first)...)
		if second.Items[0].Attempts != 2 {
			t.Errorf("attempts %d", second.Items[0].Attempts)
		}
		if accepted, stale := e.complete(report(first)); accepted != 0 || stale != 4 {
			t.Errorf("late completion: accepted %d stale %d", accepted, stale)
		}
		e.pending(out[0])
		if accepted, stale := e.complete(report(second)); accepted != 4 || stale != 0 {
			t.Errorf("accepted %d stale %d", accepted, stale)
		}
		if accepted, stale := e.complete(report(second)); accepted != 0 || stale != 4 {
			t.Errorf("repeated completion: accepted %d stale %d", accepted, stale)
		}
		o := e.outcome(out[0])
		if o.Err != nil || o.Result.Label != "ok" || o.BatchID != second.ID || o.BatchSize != 4 ||
			o.ModelRevision != "rev" || o.QueueTime != 10*time.Second {
			t.Errorf("outcome %+v", o)
		}
		if n := testutil.ToFloat64(e.m.Retries.WithLabelValues(model, "interactive", "lease_expired")); n != 4 {
			t.Errorf("retries %v", n)
		}
		if n := testutil.ToFloat64(e.m.Items.WithLabelValues(model, "interactive", "stale")); n != 8 {
			t.Errorf("stale items %v", n)
		}
		if n := e.store.callCount(); n != 0 {
			t.Errorf("%d store calls for interactive batches", n)
		}
	})
	bubble(t, "retries go before newer items", nil, func(t *testing.T, e *env) {
		e.submitN(4)
		first := e.claim("w")
		e.submitN(4)
		e.fail(first, true)
		e.wantIDs(e.claim("w"), ids(first)...)
	})
	bubble(t, "attempts run out", nil, func(t *testing.T, e *env) {
		out := e.submitN(1)
		e.fail(e.claim("w"), true)
		e.pending(out[0])
		e.fail(e.claim("w"), true)
		if o := e.outcome(out[0]); o.Err != nil || o.Result.Err == nil || !o.Result.Err.Retryable || o.Result.Err.Code != "boom" {
			t.Errorf("outcome %+v", o)
		}
		e.empty()
	})
	bubble(t, "permanent failure is not retried", nil, func(t *testing.T, e *env) {
		out := e.submitN(1)
		e.fail(e.claim("w"), false)
		if o := e.outcome(out[0]); o.Result.Err == nil || o.Result.Err.Retryable {
			t.Errorf("outcome %+v", o)
		}
		e.empty()
	})
	bubble(t, "deadline passes before the retry", nil, func(t *testing.T, e *env) {
		_, ch := e.submit(model, 10, time.Second)
		b := e.claim("w")
		time.Sleep(time.Second)
		e.fail(b, true)
		if o := e.outcome(ch); o.Err != core.ErrDeadline {
			t.Errorf("outcome %+v", o)
		}
		e.empty()
	})
	bubble(t, "odd reports", nil, func(t *testing.T, e *env) {
		out := e.submitN(4)
		b := e.claim("w")
		id := ids(b)
		r := core.BatchReport{WorkerID: "w", BatchID: b.ID, Results: []core.ItemResult{
			{ItemID: id[0], Label: "first"}, {ItemID: id[0], Label: "second"}, {ItemID: "unknown", Label: "x"},
			{ItemID: id[1], Err: &core.ItemError{Code: "invalid_input"}},
			{ItemID: id[2], Err: &core.ItemError{Code: "flaky", Retryable: true}},
		}}
		if accepted, stale := e.complete(r); accepted != 3 || stale != 0 {
			t.Errorf("accepted %d stale %d", accepted, stale)
		}
		if o := e.outcome(out[0]); o.Result.Label != "first" {
			t.Errorf("outcome %+v", o)
		}
		if o := e.outcome(out[1]); o.Result.Err == nil || o.Result.Err.Code != "invalid_input" {
			t.Errorf("outcome %+v", o)
		}
		e.wantIDs(e.claim("w"), id[2], id[3]) // failed and missing
	})
	bubble(t, "another worker cannot settle the batch", nil, func(t *testing.T, e *env) {
		out := e.submitN(1)
		b := e.claim("w")
		r := report(b)
		r.WorkerID = "impostor"
		if accepted, stale := e.complete(r); accepted != 0 || stale != 1 {
			t.Errorf("accepted %d stale %d", accepted, stale)
		}
		e.pending(out[0])
	})
}

func TestRenew(t *testing.T) {
	bubble(t, "interactive", nil, func(t *testing.T, e *env) {
		_, ch := e.submit(model, 10, 10*time.Minute)
		b := e.claim("w")
		for range 29 { // up to 58 s, well past the 10 s lease
			time.Sleep(2 * time.Second)
			if err := e.s.Renew(t.Context(), "w", b.ID); err != nil {
				t.Fatal(err)
			}
		}
		e.pending(ch)
		if again := e.poll(time.Second, "w2"); again != nil {
			t.Fatal("renewed batch was reassigned")
		}
		began := time.Now()
		e.claim("w2")
		if got := time.Since(began); got != time.Second { // 60 s after the claim
			t.Errorf("lease ended %v later", got)
		}
		if err := e.s.Renew(t.Context(), "w", b.ID); err != core.ErrNotFound {
			t.Errorf("renewing an expired lease: %v", err)
		}
	})
	bubble(t, "background", nil, func(t *testing.T, e *env) {
		e.store.addJob(model, 1, 10)
		b := e.claim("w")
		for range 32 {
			time.Sleep(2 * time.Second)
			if err := e.s.Renew(t.Context(), "w", b.ID); err != nil && !errors.Is(err, core.ErrNotFound) {
				t.Fatal(err)
			}
		}
		if got := e.store.renewals; got[0] != 10*time.Second || got[28] != 2*time.Second {
			t.Errorf("renewed for %v", got)
		}
	})
}

func TestUnknownBatchesGoToTheStore(t *testing.T) {
	bubble(t, "", nil, func(t *testing.T, e *env) {
		e.complete(core.BatchReport{WorkerID: "w", BatchID: "b1"})
		e.fail(&core.Batch{WorkerID: "w", ID: "b2"}, true)
		if err := e.s.Renew(t.Context(), "w", "b3"); err != core.ErrNotFound {
			t.Error(err)
		}
		e.s.ReleaseWorker(t.Context(), "w")
		want := []string{"complete w b1", "fail w b2", "renew w b3", "release w"}
		if !slices.Equal(e.store.calls, want) {
			t.Errorf("store saw %q", e.store.calls)
		}
	})
}

func TestReleaseWorker(t *testing.T) {
	bubble(t, "", nil, func(t *testing.T, e *env) {
		e.submitN(4)
		first := e.claim("w1")
		parked := make(chan *core.Batch)
		go func() { parked <- e.poll(time.Minute, "w1") }()
		synctest.Wait()
		e.s.ReleaseWorker(t.Context(), "w1")
		if b := <-parked; b != nil {
			t.Error("a released worker was given work")
		}
		e.wantIDs(e.claim("w2"), ids(first)...)
		if n := testutil.ToFloat64(e.m.Retries.WithLabelValues(model, "interactive", "worker_lost")); n != 4 {
			t.Errorf("retries %v", n)
		}
	})
	bubble(t, "during a background claim", nil, func(t *testing.T, e *env) {
		e.store.delay = 100 * ms
		e.store.addJob(model, 1, 10)
		go func() {
			time.Sleep(50 * ms)
			e.s.ReleaseWorker(t.Context(), "w")
		}()
		if b := e.poll(time.Minute, "w"); b != nil {
			t.Error("a released worker was given work")
		}
		if e.store.Backlog(model).Pending != 1 {
			t.Error("the claimed item was not returned")
		}
		e.empty()
	})
}

func TestClaimCancellation(t *testing.T) {
	bubble(t, "while parked", nil, func(t *testing.T, e *env) {
		ctx, cancel := context.WithTimeout(t.Context(), 5*ms)
		defer cancel()
		e.submitN(1) // ready after 10 ms
		if b, err := e.s.Claim(ctx, "w1", []string{model}); b != nil || err != nil {
			t.Errorf("got %v, %v", b, err)
		}
		if b := e.claim("w2"); b.Items[0].Attempts != 1 {
			t.Errorf("attempts %d", b.Items[0].Attempts)
		}
	})
	bubble(t, "after the grant", nil, func(t *testing.T, e *env) {
		ctx, cancel := context.WithCancel(t.Context())
		first, _ := e.submit(model, 10, time.Minute)
		e.submitN(3)
		cancel()
		if b, err := e.s.Claim(ctx, "w1", []string{model}); b != nil || err != nil {
			t.Errorf("got %v, %v", b, err)
		}
		b := e.claim("w2")
		if b.Items[0].ID != first || b.Items[0].Attempts != 1 {
			t.Errorf("first item %+v", b.Items[0])
		}
		if n := testutil.ToFloat64(e.m.Batches.WithLabelValues(model, "interactive")); n != 1 {
			t.Errorf("%v batches counted", n)
		}
	})
	bubble(t, "during a background claim", nil, func(t *testing.T, e *env) {
		e.store.delay = 100 * ms
		e.store.addJob(model, 1, 10)
		ctx, cancel := context.WithCancel(t.Context())
		time.AfterFunc(50*ms, cancel)
		if b, err := e.s.Claim(ctx, "w1", []string{model}); b != nil || err != nil {
			t.Errorf("got %v, %v", b, err)
		}
		e.claim("w2")
	})
	bubble(t, "poll without waiting", nil, func(t *testing.T, e *env) {
		if b := e.poll(0, "w"); b != nil {
			t.Error("got a batch from nowhere")
		}
		e.submitN(4)
		if b := e.poll(0, "w"); b == nil {
			t.Error("a ready batch was not returned")
		}
	})
}

func TestStoreTrouble(t *testing.T) {
	bubble(t, "errors", policy("fifo"), func(t *testing.T, e *env) {
		e.store.err = errStore
		e.store.addJob(model, 10, 10)
		go func() {
			time.Sleep(20 * ms)
			e.submitN(4)
		}()
		began := time.Now()
		b := e.claim("w")
		if b.Class != core.Interactive || time.Since(began) != 20*ms {
			t.Errorf("%s after %v", b.Class, time.Since(began))
		}
		e.complete(report(b))
		if b := e.poll(time.Minute, "w"); b != nil {
			t.Error("unexpected batch")
		}
		// 0, 0.5, 1.5, 3.5, 7.5, 15.5 s and every 10 s from there.
		if n := len(e.store.claims); n < 9 || n > 11 {
			t.Errorf("%d attempts in a minute", n)
		}
		e.store.mu.Lock()
		e.store.err = nil
		e.store.mu.Unlock()
		if b := e.claim("w"); b.Class != core.Background {
			t.Error("background work did not resume")
		}
	})
	bubble(t, "slow store", policy("fifo"), func(t *testing.T, e *env) {
		e.store.delay = time.Hour
		e.store.addJob(model, 10, 10)
		time.Sleep(ms)
		e.submitN(4)
		began := time.Now()
		if b := e.claim("w"); b.Class != core.Interactive || time.Since(began) != storeClaimTimeout {
			t.Errorf("%s after %v", b.Class, time.Since(began))
		}
	})
	bubble(t, "backlog without items", nil, func(t *testing.T, e *env) {
		e.store.hidden = true
		e.store.addJob(model, 10, 10)
		if b := e.poll(time.Second, "w"); b != nil {
			t.Error("unexpected batch")
		}
		if n := len(e.store.claims); n > 21 {
			t.Errorf("%d claims in a second", n)
		}
	})
	// Two parked workers and work for one: the other must not claim too.
	bubble(t, "no double claim", nil, func(t *testing.T, e *env) {
		e.store.delay = 10 * ms
		var wg sync.WaitGroup
		got := make([]*core.Batch, 2)
		for i := range got {
			wg.Go(func() { got[i] = e.poll(time.Second, fmt.Sprint("w", i)) })
		}
		synctest.Wait()
		e.store.addJob(model, 3, 10)
		wg.Wait()
		if len(e.store.claims) != 1 || (got[0] == nil) == (got[1] == nil) {
			t.Errorf("%d claims", len(e.store.claims))
		}
	})
}

// Whenever one worker frees up work, a worker that is already parked gets it at
// once rather than at its next poll.
func TestParkedWorkerIsWoken(t *testing.T) {
	// park starts a claim by w2 and returns how long it takes to get a batch.
	park := func(e *env) <-chan time.Duration {
		took := make(chan time.Duration, 1)
		go func() {
			began := time.Now()
			if e.poll(time.Minute, "w2") == nil {
				took <- -1
				return
			}
			took <- time.Since(began)
		}()
		return took
	}
	bubble(t, "retry", nil, func(t *testing.T, e *env) {
		e.submitN(4)
		b := e.claim("w1")
		took := park(e)
		time.Sleep(30 * ms)
		r := report(b)
		r.Results = r.Results[1:]
		e.complete(r)
		if d := <-took; d != 30*ms {
			t.Errorf("woken after %v", d)
		}
	})
	bubble(t, "failed batch", nil, func(t *testing.T, e *env) {
		e.submitN(4)
		b := e.claim("w1")
		took := park(e)
		time.Sleep(30 * ms)
		e.fail(b, true)
		if d := <-took; d != 30*ms {
			t.Errorf("woken after %v", d)
		}
	})
	bubble(t, "backlog left by a small claim", func(c *config.Config) { c.Batching.BackgroundMaxTokens = 100 }, func(t *testing.T, e *env) {
		e.store.delay = 10 * ms
		e.store.addJob(model, 3, 100)
		time.AfterFunc(0, func() { e.poll(time.Minute, "w1") })
		time.Sleep(ms)
		if d := <-park(e); d != 19*ms { // the rest of the first claim, then its own
			t.Errorf("woken after %v", d)
		}
	})
	bubble(t, "background claim that failed for a cancelled worker", nil, func(t *testing.T, e *env) {
		e.store.delay, e.store.err = 10*ms, errStore
		e.store.addJob(model, 3, 100)
		ctx, cancel := context.WithCancel(t.Context())
		go func() {
			if b, err := e.s.Claim(ctx, "w1", []string{model}); b != nil || err != nil {
				t.Errorf("got %v, %v", b, err)
			}
			e.store.mu.Lock()
			e.store.err = nil
			e.store.mu.Unlock()
		}()
		time.Sleep(ms)
		cancel()
		if d := <-park(e); d != 9*ms+errorPause+10*ms {
			t.Errorf("woken after %v", d)
		}
	})
}

func TestShutdown(t *testing.T) {
	bubble(t, "", nil, func(t *testing.T, e *env) {
		running := e.submitN(4)
		b := e.claim("w")
		waiting := e.submitN(2)
		parked := make(chan error)
		go func() {
			_, err := e.s.Claim(t.Context(), "w2", []string{other})
			parked <- err
		}()
		synctest.Wait()
		e.stop()
		if err := <-parked; err != core.ErrShuttingDown {
			t.Errorf("parked claim: %v", err)
		}
		for _, ch := range append(running, waiting...) {
			if o := e.outcome(ch); o.Err != core.ErrShuttingDown {
				t.Errorf("outcome %+v", o)
			}
		}
		if _, err := e.s.Submit(core.Item{ID: "x", Model: model}); err != core.ErrShuttingDown {
			t.Errorf("submit: %v", err)
		}
		if _, err := e.s.Claim(t.Context(), "w", []string{model}); err != core.ErrShuttingDown {
			t.Errorf("claim: %v", err)
		}
		if accepted, stale := e.complete(report(b)); accepted != 0 || stale != 4 {
			t.Errorf("accepted %d stale %d", accepted, stale)
		}
		e.empty()
	})
}

func TestGaugesAndCompletionMetrics(t *testing.T) {
	bubble(t, "", nil, func(t *testing.T, e *env) {
		e.submitN(3)
		e.store.addJob(model, 5, 10)
		time.Sleep(1500 * ms)
		for _, c := range []struct {
			class string
			depth float64
		}{{"interactive", 3}, {"background", 5}} {
			if n := testutil.ToFloat64(e.m.QueueDepth.WithLabelValues(model, c.class)); n != c.depth {
				t.Errorf("%s depth %v", c.class, n)
			}
			if n := testutil.ToFloat64(e.m.OldestWait.WithLabelValues(model, c.class)); n != 1 {
				t.Errorf("%s oldest wait %v", c.class, n)
			}
		}
		for range 2 {
			b := e.claim("w")
			r := report(b)
			r.PaddedTokens = r.ActualTokens + 7
			e.complete(r)
			class := b.Class.String()
			if n := testutil.ToFloat64(e.m.Tokens.WithLabelValues(model, class, "padding")); n != 7 {
				t.Errorf("%s padding %v", class, n)
			}
			if n := testutil.ToFloat64(e.m.Tokens.WithLabelValues(model, class, "actual")); n != float64(r.ActualTokens) {
				t.Errorf("%s tokens %v", class, n)
			}
			if n := testutil.ToFloat64(e.m.Batches.WithLabelValues(model, class)); n != 1 {
				t.Errorf("%s batches %v", class, n)
			}
		}
	})
}

// Many submitters against workers that complete, fail, stall and crash. Every
// item must get exactly one outcome and nothing may be left behind.
func TestStress(t *testing.T) {
	for i, p := range []string{"fifo", "priority", "weighted", "deadline"} {
		bubble(t, p, func(c *config.Config) {
			c.Scheduler.Policy = p
			c.Scheduler.ReservedWorkers = i % 2
			c.Batching.MaxBatchSize = 8
			c.Batching.LengthAware = true
			c.Leases.LeaseMS, c.Leases.MaxBatchMS = 300, 600
		}, func(t *testing.T, e *env) { stress(t, e) })
	}
}

func stress(t *testing.T, e *env) {
	const submitters, perSubmitter, workers = 40, 150, 8
	e.live = workers
	ctx, stopWorkers := context.WithCancel(t.Context())
	var crew, clients sync.WaitGroup
	crew.Go(func() {
		for ctx.Err() == nil {
			time.Sleep(50 * ms)
			e.store.reap()
		}
	})
	for w := range workers {
		crew.Go(func() {
			rng := rand.New(rand.NewSource(int64(w)))
			id := fmt.Sprint("w", w)
			for ctx.Err() == nil {
				poll, cancel := context.WithCancel(ctx)
				if rng.Intn(4) == 0 {
					time.AfterFunc(time.Duration(rng.Intn(8))*ms, cancel)
				}
				b, err := e.s.Claim(poll, id, [][]string{{model}, {model, other}, {other}}[w%3])
				cancel()
				if err != nil {
					t.Error(err)
				}
				if b == nil {
					continue
				}
				time.Sleep(time.Duration(1+rng.Intn(20)) * ms)
				r := report(b)
				switch rng.Intn(10) {
				case 0:
					e.fail(b, true)
				case 1:
					e.s.ReleaseWorker(t.Context(), id)
					e.complete(r)
				case 2: // stalls past the lease, then reports anyway
					time.Sleep(400 * ms)
					e.complete(r)
				case 3: // crashes without a word
				case 4:
					r.Results = r.Results[:len(r.Results)/2]
					e.complete(r)
				case 5:
					for i := range r.Results {
						if rng.Intn(2) == 0 {
							r.Results[i] = core.ItemResult{ItemID: r.Results[i].ItemID, Err: &core.ItemError{Code: "x", Retryable: rng.Intn(2) == 0}}
						}
					}
					e.complete(r)
				case 6:
					_ = e.s.Renew(t.Context(), id, b.ID)
					e.complete(r)
					e.complete(r)
				default:
					e.complete(r)
				}
			}
		})
	}
	for range 50 {
		e.store.addJob(model, 10, 50)
		e.store.addJob(other, 5, 100)
		time.Sleep(time.Nanosecond) // ids come from the clock
	}

	var mu sync.Mutex
	outcomes := map[string]int{}
	for c := range submitters {
		clients.Go(func() {
			rng := rand.New(rand.NewSource(int64(1000 + c)))
			for i := range perSubmitter {
				time.Sleep(time.Duration(rng.Intn(10)) * ms)
				id := fmt.Sprintf("%d-%d", c, i)
				ch, err := e.s.Submit(core.Item{ID: id, ClientID: fmt.Sprint(c), Model: []string{model, other}[rng.Intn(2)],
					EstTokens: 1 + rng.Intn(256), Arrived: time.Now(), Deadline: time.Now().Add(time.Duration(20+rng.Intn(1000)) * ms)})
				what := ""
				switch {
				case err != nil:
					what = err.Error()
				case rng.Intn(10) == 0:
					time.Sleep(time.Duration(rng.Intn(20)) * ms)
					e.s.Abandon(id)
					what = "abandoned"
				default:
					o := <-ch // a lost item deadlocks the bubble, which fails the test
					switch {
					case o.Err != nil:
						what = o.Err.Error()
					case o.Result.ItemID != id:
						t.Errorf("%s got the result of %q", id, o.Result.ItemID)
					case o.Result.Err != nil:
						what = "failed"
					default:
						what = "ok"
					}
					defer func() { // checked again when everything has settled
						select {
						case o := <-ch:
							t.Errorf("%s got a second outcome %+v", id, o)
						default:
						}
					}()
				}
				mu.Lock()
				outcomes[what]++
				mu.Unlock()
			}
		})
	}
	clients.Wait()
	for len(e.store.doneItems()) < 750 {
		time.Sleep(100 * ms)
	}
	stopWorkers()
	crew.Wait()
	time.Sleep(time.Second) // leases of crashed workers
	synctest.Wait()

	total := 0
	for _, n := range outcomes {
		total += n
	}
	t.Logf("%v", outcomes)
	if total != submitters*perSubmitter || outcomes["ok"] < total/2 {
		t.Errorf("%d outcomes for %d items: %v", total, submitters*perSubmitter, outcomes)
	}
	for id, n := range e.store.doneItems() {
		if n != 1 {
			t.Errorf("background item %s committed %d times", id, n)
		}
	}
	e.empty()
}
