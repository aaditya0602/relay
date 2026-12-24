package scheduler

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
)

// hardware is how long a batch really takes, which the scheduler has to find out.
type hardware struct {
	name            string
	fixed, perToken time.Duration
	timeout         time.Duration // of the requests sent to it
	maxTokens       int           // batching.max_batch_tokens
	background      int           // batching.background_max_tokens
}

var (
	// Time grows with the tokens. Batching gains nothing, and 32 long texts take
	// 13 s while the callers wait for 5.
	cpu = hardware{"cpu", 20 * ms, 1600 * time.Microsecond, 5 * time.Second, 4096, 1024}
	// Nearly all of the time is fixed, so a batch of one yields a thirtieth of
	// what a full batch does, and only half of the timeout is left for waiting.
	// The defaults suit a CPU, so both caps are raised.
	gpu = hardware{"gpu", 800 * ms, 20 * time.Microsecond, 2 * time.Second, 0, 4096}
)

type phase struct {
	load float64 // relative to the capacity
	last time.Duration
}

type simulation struct {
	hw       hardware
	policy   string
	phases   []phase
	jobs     bool                                            // keep background work queued
	slowdown func(worker int, elapsed time.Duration) float64 // nil means none
	estimate float64                                         // estimated over real tokens, 0 means 1
}

type request struct {
	at       time.Duration // since the start
	long     bool
	answered bool // with a result, before the deadline
	queued   time.Duration
}

type simulated struct {
	requests   [][]request // by phase
	background int         // items completed
}

const simWorkers = 2

// textLength follows the SciFact texts of the benchmarks, half queries and half
// documents. Most documents are cut to the model's limit and so equally long.
func textLength(rng *rand.Rand) int {
	if rng.Intn(2) == 0 {
		return min(64, max(8, int(22*math.Exp(0.35*rng.NormFloat64()))))
	}
	if rng.Float64() < 0.84 {
		return 256
	}
	return 100 + rng.Intn(156)
}

// serve claims and runs batches until ctx or the scheduler ends. Execution
// times vary by a fifth or so around the hardware's.
func (sim simulation) serve(e *env, worker int, began time.Time) {
	rng := rand.New(rand.NewSource(int64(worker)))
	for {
		b, err := e.s.Claim(e.t.Context(), fmt.Sprint("w", worker), []string{model})
		if b == nil || err != nil {
			return
		}
		r := report(b)
		r.PaddedTokens = int(float64(r.PaddedTokens) / sim.estimate)
		work := float64(sim.hw.fixed+time.Duration(r.PaddedTokens)*sim.hw.perToken) * math.Exp(0.2*rng.NormFloat64())
		for renewed := time.Now(); work > 0; {
			factor := 1.0
			if sim.slowdown != nil {
				factor = sim.slowdown(worker, time.Since(began))
			}
			step := min(time.Duration(work*factor)+1, 500*ms)
			time.Sleep(step)
			work -= float64(step) / factor
			if time.Since(renewed) >= 2*time.Second {
				renewed = time.Now()
				_ = e.s.Renew(e.t.Context(), b.WorkerID, b.ID)
			}
		}
		e.complete(r)
	}
}

// run plays Poisson arrivals against the workers.
func (sim simulation) run(t *testing.T, capacity float64) (res simulated) {
	if sim.estimate == 0 {
		sim.estimate = 1
	}
	synctest.Test(t, func(t *testing.T) {
		e := start(t, func(c *config.Config) {
			c.Batching = config.Default().Batching
			c.Batching.MaxBatchTokens = sim.hw.maxTokens
			c.Batching.BackgroundMaxTokens = sim.hw.background
			c.Scheduler.Policy = sim.policy
		})
		e.live = simWorkers
		if sim.jobs {
			e.store.addJob(model, 20000, 100)
		}
		began := time.Now()
		var crew sync.WaitGroup
		for w := range simWorkers {
			crew.Go(func() { sim.serve(e, w, began) })
		}

		rng := rand.New(rand.NewSource(42))
		var results []<-chan core.Outcome
		next, end := began, began
		for _, p := range sim.phases {
			var requests []request
			next, end = end, end.Add(p.last)
			for {
				next = next.Add(time.Duration(rng.ExpFloat64() / (p.load * capacity) * float64(time.Second)))
				if !next.Before(end) {
					break
				}
				time.Sleep(time.Until(next))
				tokens := textLength(rng)
				id := fmt.Sprint(len(results))
				ch, err := e.s.Submit(core.Item{ID: id, Model: model, EstTokens: max(1, int(float64(tokens)*sim.estimate)),
					Arrived: next, Deadline: next.Add(sim.hw.timeout)})
				if err != nil {
					ch = nil // queue full
				}
				results = append(results, ch)
				requests = append(requests, request{at: next.Sub(began), long: tokens >= 100})
			}
			res.requests = append(res.requests, requests)
		}
		time.Sleep(time.Until(end))
		res.background = len(e.store.doneItems())
		time.Sleep(sim.hw.timeout)
		synctest.Wait()
		i := 0
		for _, requests := range res.requests {
			for j := range requests {
				if ch := results[i]; ch != nil {
					o := e.outcome(ch)
					requests[j].answered = o.Err == nil && o.Result.Err == nil
					requests[j].queued = o.QueueTime
				}
				i++
			}
		}
		e.stop()
		crew.Wait()
	})
	return res
}

// capacity is the rate at which the workers clear a long queue when nothing expires.
func (hw hardware) capacity(t *testing.T) (rate float64) {
	synctest.Test(t, func(t *testing.T) {
		e := start(t, func(c *config.Config) {
			c.Batching = config.Default().Batching
			c.Batching.MaxBatchTokens = hw.maxTokens
		})
		const items = 960
		rng := rand.New(rand.NewSource(1))
		for range items {
			e.submit(model, textLength(rng), time.Hour)
		}
		began := time.Now()
		for done := 0; done < items; {
			b := e.claim("w")
			r := report(b)
			time.Sleep(hw.fixed + time.Duration(r.PaddedTokens)*hw.perToken)
			_ = e.s.Renew(t.Context(), "w", b.ID)
			e.complete(r)
			done += len(b.Items)
		}
		rate = simWorkers * items / time.Since(began).Seconds()
	})
	return rate
}

// answered is the share of requests answered in time.
func answered(requests []request, count func(request) bool) float64 {
	n, good := 0, 0
	for _, r := range requests {
		if count(r) {
			n++
			if r.answered {
				good++
			}
		}
	}
	return float64(good) / float64(n)
}

func all(request) bool     { return true }
func long(r request) bool  { return r.long }
func short(r request) bool { return !r.long }

// goodput is the rate of answers in time over the capacity.
func goodput(requests []request, last time.Duration, capacity float64) float64 {
	return answered(requests, all) * float64(len(requests)) / last.Seconds() / capacity
}

var policies = []string{"fifo", "priority", "weighted", "deadline"}

func TestGoodputUnderLoad(t *testing.T) {
	t.Parallel()
	const last = 90 * time.Second
	for _, hw := range []hardware{cpu, gpu} {
		capacity := hw.capacity(t)
		for _, p := range policies {
			report := ""
			for _, load := range []float64{0.5, 0.9, 1.2, 2, 4} {
				sim := simulation{hw: hw, policy: p, phases: []phase{{0.3, 15 * time.Second}, {load, last}}}
				requests := sim.run(t, capacity).requests[1]
				got, longs := goodput(requests, last, capacity), answered(requests, long)
				shorts := answered(requests, short)
				report += fmt.Sprintf("  %.1fx: %.2f (%.0f%%, %.0f%%)", load, got, 100*shorts, 100*longs)
				offered := float64(len(requests)) / last.Seconds() / capacity
				if want := 0.8 * min(offered, 1); got < want {
					t.Errorf("%s, %s at %.1f times the capacity: goodput %.2f, want %.2f", hw.name, p, load, got, want)
				}
				// Short texts cost less, so they must not fare worse than long ones.
				if shorts < 0.8*longs {
					t.Errorf("%s, %s at %.1f times the capacity: %.0f%% of the short texts answered, but %.0f%% of the long ones",
						hw.name, p, load, 100*shorts, 100*longs)
				}
				// Long texts cost more and are given up more often, but not always.
				if load <= 2 && longs < 0.25 {
					t.Errorf("%s, %s at %.1f times the capacity: %.0f%% of the long texts answered", hw.name, p, load, 100*longs)
				}
			}
			t.Logf("%s, capacity %.0f/s, %-8s goodput/capacity (short, long texts answered):%s", hw.name, capacity, p, report)
		}
	}
}

// Under fifo one large job goes before everything that arrives after it, so
// there is nothing to measure.
func TestGoodputNextToBackgroundWork(t *testing.T) {
	t.Parallel()
	const last = 90 * time.Second
	for _, hw := range []hardware{cpu, gpu} {
		capacity := hw.capacity(t)
		background := map[string]int{}
		for p, want := range map[string]float64{"priority": 0.8, "deadline": 0.8, "weighted": 0.5} {
			sim := simulation{hw: hw, policy: p, jobs: true, phases: []phase{{0.3, 15 * time.Second}, {2, last}}}
			res := sim.run(t, capacity)
			got := goodput(res.requests[1], last, capacity)
			background[p] = res.background
			t.Logf("%s, %s: goodput %.2f, %d background items", hw.name, p, got, res.background)
			if got < want {
				t.Errorf("%s, %s: goodput %.2f, want %.2f", hw.name, p, got, want)
			}
		}
		if background["weighted"] < background["priority"]*3/2 {
			t.Errorf("%s: background got no share of its own under weighted: %v", hw.name, background)
		}
	}
}

func TestRecoveryAfterOverload(t *testing.T) {
	t.Parallel()
	for _, hw := range []hardware{cpu, gpu} {
		capacity := hw.capacity(t)
		for _, p := range policies {
			sim := simulation{hw: hw, policy: p, phases: []phase{{0.5, 15 * time.Second}, {4, 30 * time.Second}, {0.5, 60 * time.Second}}}
			after := sim.run(t, capacity).requests[2]
			first := answered(after, func(r request) bool { return r.at < 50*time.Second })
			later := answered(after, func(r request) bool { return r.at >= 50*time.Second })
			t.Logf("%s, %s: answered %.2f in the first 5 s after the overload, %.2f from then on", hw.name, p, first, later)
			if first < 0.6 || later < 0.9 {
				t.Errorf("%s, %s: the overload outlasted the load", hw.name, p)
			}
		}
	}
}

// A short queue offers fewer texts of similar length. If that made batches less
// efficient, a load below the capacity could keep a backlog alive for good.
func TestBacklogClears(t *testing.T) {
	t.Parallel()
	capacity := cpu.capacity(t)
	sim := simulation{hw: cpu, policy: "weighted", phases: []phase{{0.5, 15 * time.Second}, {2, 20 * time.Second}, {0.85, 90 * time.Second}}}
	var waits []time.Duration
	for _, r := range sim.run(t, capacity).requests[2] {
		if r.at >= 65*time.Second { // 30 s after the overload
			waits = append(waits, r.queued)
		}
	}
	slices.Sort(waits)
	median := waits[len(waits)/2]
	t.Logf("median wait %v at 0.85 times the capacity of %.1f/s", median, capacity)
	if median > time.Second {
		t.Errorf("median wait %v long after the overload", median)
	}
}

func TestWrongEstimatesDoNotLast(t *testing.T) {
	t.Parallel()
	changed := func(factor float64, workers int) func(int, time.Duration) float64 {
		return func(w int, at time.Duration) float64 {
			if w < workers && at >= 20*time.Second && at < 50*time.Second {
				return factor
			}
			return 1
		}
	}
	for _, hw := range []hardware{cpu, gpu} {
		capacity := hw.capacity(t)
		for _, tc := range []struct {
			name     string
			estimate float64
			slowdown func(int, time.Duration) float64
		}{
			{"tokens estimated at half", 0.5, nil},
			{"tokens estimated at double", 2, nil},
			{"one worker 3x slower for a while", 1, changed(3, 1)},
			{"both workers 3x slower for a while", 1, changed(3, 2)},
			{"both workers 20x slower for a while", 1, changed(20, 2)},
			{"both workers 3x faster for a while", 1, changed(1.0/3, 2)},
		} {
			sim := simulation{hw: hw, policy: "weighted", estimate: tc.estimate, slowdown: tc.slowdown,
				phases: []phase{{0.7, 20 * time.Second}, {0.7, 30 * time.Second}, {0.7, 20 * time.Second}, {0.7, 40 * time.Second}}}
			res := sim.run(t, capacity)
			report := ""
			for _, r := range res.requests {
				report += fmt.Sprintf(" %.2f", answered(r, all))
			}
			t.Logf("%s, %s: answered before, during, 0-20 s and 20-60 s after%s", hw.name, tc.name, report)
			if got := answered(res.requests[3], all); got < 0.8 {
				t.Errorf("%s, %s: still only %.2f answered", hw.name, tc.name, got)
			}
		}
	}
}
