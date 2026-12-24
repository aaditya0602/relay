package scheduler

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

var t0 = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

func at(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }

func TestChoose(t *testing.T) {
	const ms = time.Millisecond
	ready := func(head, urgent int) flow {
		return flow{class: core.Interactive, head: at(head), urgent: at(urgent), ready: true}
	}
	forming := func(head, urgent int) flow {
		return flow{class: core.Interactive, head: at(head), urgent: at(urgent)}
	}
	background := func(head int, exec time.Duration) flow {
		return flow{class: core.Background, head: at(head), exec: exec, ready: true}
	}
	tagged := func(f flow, tag float64) flow { f.tag = tag; return f }

	for _, tc := range []struct {
		name, policy string
		flows        []flow
		want         int
	}{
		{"nothing to do", "fifo", nil, -1},
		{"older background first", "fifo", []flow{ready(20, 900), background(10, 0)}, 1},
		{"older interactive first", "fifo", []flow{background(10, 0), ready(5, 900)}, 1},
		{"older interactive still forming", "fifo", []flow{background(10, 0), forming(5, 900)}, -1},
		{"younger interactive forming", "fifo", []flow{forming(20, 900), background(10, 0)}, 1},
		{"forming does not block another model", "fifo", []flow{forming(5, 900), ready(8, 900)}, 1},

		{"interactive before older background", "priority", []flow{background(1, 0), ready(90, 900)}, 1},
		{"forming holds background", "priority", []flow{background(1, 0), forming(90, 900)}, -1},
		{"background when interactive is empty", "priority", []flow{background(1, 0)}, 0},
		{"oldest model first", "priority", []flow{ready(9, 100), ready(7, 900)}, 1},

		{"smallest tag", "weighted", []flow{tagged(ready(1, 900), 5), tagged(background(9, 0), 4)}, 1},
		{"tie goes to interactive", "weighted", []flow{tagged(background(1, 0), 4), tagged(ready(9, 900), 4)}, 1},
		{"forming with smaller tag holds", "weighted", []flow{tagged(background(1, 0), 4), tagged(forming(9, 900), 3)}, -1},
		{"forming with larger tag does not", "weighted", []flow{tagged(background(1, 0), 2), tagged(forming(9, 900), 3)}, 0},

		{"earliest deadline", "deadline", []flow{ready(1, 900), ready(9, 300)}, 1},
		{"ready interactive before background", "deadline", []flow{background(1, 0), ready(9, 9000)}, 1},
		// Now is 100 and the margin 50.
		{"slack exactly covers background", "deadline", []flow{forming(95, 350), background(1, 200*ms)}, 1},
		{"slack does not cover background", "deadline", []flow{forming(95, 349), background(1, 200*ms)}, -1},
		{"slack too small for one model only", "deadline",
			[]flow{forming(95, 349), background(1, 200*ms), background(2, 100*ms)}, 2},
		{"no interactive", "deadline", []flow{background(1, time.Hour)}, 0},
	} {
		t.Run(tc.policy+"/"+tc.name, func(t *testing.T) {
			if got := choose(tc.policy, at(100), 50*ms, tc.flows); got != tc.want {
				t.Errorf("chose %d, want %d", got, tc.want)
			}
		})
	}

	// The item's own execution time comes out of its slack.
	slow := forming(95, 350)
	slow.exec = ms
	if got := choose("deadline", at(100), 50*ms, []flow{slow, background(1, 200*ms)}); got != -1 {
		t.Errorf("chose %d although the interactive item could no longer finish", got)
	}
}

func TestReadyAt(t *testing.T) {
	const ms = time.Millisecond
	if got := readyAt(at(0), at(1000), 10*ms, 100*ms, 50*ms); !got.Equal(at(10)) {
		t.Errorf("relaxed deadline: %v", got.Sub(t0))
	}
	if got := readyAt(at(0), at(155), 10*ms, 100*ms, 50*ms); !got.Equal(at(5)) {
		t.Errorf("tight deadline: %v", got.Sub(t0))
	}
}

func entries(tokens ...int) []*entry {
	out := make([]*entry, len(tokens))
	for i, n := range tokens {
		out[i] = &entry{item: core.Item{ID: fmt.Sprint(i), EstTokens: n, Arrived: at(i), Deadline: at(1e6)}}
	}
	return out
}

func tokensOf(items []*entry) []int {
	out := []int{}
	for _, e := range items {
		out = append(out, e.item.EstTokens)
	}
	return out
}

// unknown is a scheduler without a history: nothing is predicted.
func unknown(rows int) limits { return limits{rows: rows, workers: 1, now: at(0)} }

func linearly(fixed, perToken float64) estimate {
	return estimate{low: line{fixed, perToken}, high: line{fixed, perToken}}
}

func TestForm(t *testing.T) {
	check := func(name string, items []*entry, lengthAware bool, batch, rest []int) {
		t.Helper()
		b, r := form(items, unknown(3), lengthAware)
		if !slices.Equal(tokensOf(b), batch) || !slices.Equal(tokensOf(r), rest) {
			t.Errorf("%s: batch %v rest %v, want %v and %v", name, tokensOf(b), tokensOf(r), batch, rest)
		}
	}
	mixed := func() []*entry { return entries(10, 200, 12, 210, 9, 11) }
	check("strict", mixed(), false, []int{10, 200, 12}, []int{210, 9, 11})
	check("closest", mixed(), true, []int{10, 9, 11}, []int{200, 12, 210})
	check("short queue", entries(10, 200), true, []int{10, 200}, []int{})

	// Three items make a batch and the window is twelve, so the last two of
	// these do not count yet however well they fit.
	items := entries(10, 200, 200, 200, 200, 200, 200, 200, 200, 200, 12, 14, 10, 10)
	b, rest := form(items, unknown(3), true)
	if got := tokensOf(b); !slices.Equal(got, []int{10, 12, 14}) {
		t.Errorf("window: batch %v", got)
	}
	// Two items of the old window are left: both go, and one from the new window.
	b, _ = form(append(rest[7:9:9], rest[9:]...), unknown(3), true)
	if got := tokensOf(b); !slices.Equal(got, []int{200, 200, 10}) {
		t.Errorf("reopened window: batch %v", got)
	}
	// A full batch of the longest takes 663 ms, so 1 s is not enough to wait for
	// one and then run.
	slow := unknown(3)
	slow.estimate = linearly(0.6, 0.0001)
	items = mixed()
	items[3].item.Deadline = at(1000)
	b, _ = form(items, slow, true)
	if got := tokensOf(b); !slices.Equal(got, []int{10, 210, 9}) {
		t.Errorf("urgent: batch %v", got)
	}
	// When everything is urgent, urgency says nothing and length decides.
	for _, e := range items {
		e.inWindow, e.item.Deadline = false, at(1000)
	}
	b, _ = form(items, slow, true)
	if got := tokensOf(b); !slices.Equal(got, []int{10, 9, 11}) {
		t.Errorf("all urgent: batch %v", got)
	}
}

// Whether short and long items belong together depends on the hardware.
func TestFormWeighsPadding(t *testing.T) {
	for _, tc := range []struct {
		name            string
		fixed, perToken float64
		want            []int
	}{
		{"time goes with the tokens", 0.01, 0.001, []int{20, 22, 24}},
		{"most of the time is fixed", 0.8, 0.00002, []int{20, 250, 22, 256, 24}},
	} {
		l := unknown(8)
		l.estimate = linearly(tc.fixed, tc.perToken)
		b, _ := form(entries(20, 250, 22, 256, 24), l, true)
		if got := tokensOf(b); !slices.Equal(got, tc.want) {
			t.Errorf("%s: batch %v, want %v", tc.name, got, tc.want)
		}
		if b, _ := form(entries(20, 250, 22, 256, 24), l, false); len(b) != 5 {
			t.Errorf("%s: strict order was not kept, batch %v", tc.name, tokensOf(b))
		}
	}
}

func TestFormLimits(t *testing.T) {
	check := func(name string, items []*entry, l limits, lengthAware bool, want ...int) {
		t.Helper()
		b, rest := form(items, l, lengthAware)
		if got := tokensOf(b); !slices.Equal(got, want) || len(b)+len(rest) != len(items) {
			t.Errorf("%s: batch %v and %d left, want %v", name, got, len(rest), want)
		}
	}
	capped := unknown(8)
	capped.tokens = 100
	check("cap on padded tokens", entries(30, 10, 30, 40, 10), capped, false, 30, 10, 30)
	check("cap, closest", entries(30, 10, 29, 40, 31), capped, true, 30, 29, 31)
	check("an item over the cap goes alone", entries(300, 10), capped, true, 300)

	// 1 ms per token and no fixed part: splitting costs nothing.
	linear := unknown(8)
	linear.estimate = linearly(0, 0.001)
	due := func(ms ...int) []*entry {
		out := entries(make([]int, len(ms))...)
		for i, d := range ms {
			out[i].item.EstTokens, out[i].item.Deadline = 100, at(d)
		}
		return out
	}
	check("sized to the earliest deadline", due(350, 9000, 9000, 9000, 9000), linear, false, 100, 100, 100)
	linear.margin = 100 * time.Millisecond
	check("margin", due(350, 9000, 9000, 9000, 9000), linear, false, 100, 100)
	linear.margin, linear.estimate.miss = 0, math.Log(1.5)
	check("usual error", due(350, 9000, 9000, 9000, 9000), linear, false, 100, 100)
	check("too late alone is left out", due(99, 350, 9000), linear, false, 100, 100)

	// 1 s whatever the size. The first item allows a batch of one only.
	flat := unknown(4)
	flat.estimate = linearly(1, 0.0001)
	head := func(d int, others ...int) []*entry { // the first item is told apart by its length
		out := due(append([]int{d}, others...)...)
		out[0].item.EstTokens = 99
		return out
	}
	check("nobody else is in a hurry", head(1010, 9000, 9000, 9000, 9000), flat, false, 99)
	check("the head would make the others late", head(1010, 1900, 1900, 1900, 1900), flat, false, 100, 100, 100, 100)
	flat.workers = 100
	check("the others start too late even with help", head(1010, 1900, 1900, 1900, 1900), flat, false, 100, 100, 100, 100)
	check("help is enough", head(1010, 2500, 2500, 2500, 2500), flat, false, 99)
}

// At most windowBatches*rows-1 younger items leave before an older one, so an
// item with k ahead of it leaves with full batch k/rows + 1 + windowBatches at the
// latest.
func TestFormWaitingBound(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	fullest := 0.0
	for round := range 400 {
		l := unknown(1 + rng.Intn(16))
		bound := windowBatches*l.rows - 1
		if round%2 == 0 {
			l.tokens = 256 + rng.Intn(256*l.rows)
		}
		if round%3 == 0 {
			l.estimate = linearly(rng.Float64(), rng.Float64()/1000)
		}
		var queue, order []*entry // order is by arrival
		limit := map[*entry]int{}
		add := func(batches, count int) {
			for range count {
				e := entries(1 + rng.Intn(256))[0]
				limit[e] = batches + len(queue)/l.rows + 1 + windowBatches
				queue, order = append(queue, e), append(order, e)
			}
		}
		add(0, rng.Intn(200))
		left := map[*entry]bool{}
		for batches := 1; len(queue) > 0; batches++ {
			head := queue[0]
			var batch []*entry
			waiting := len(queue)
			batch, queue = form(queue, l, true)
			if !slices.Contains(batch, head) {
				t.Fatal("the oldest item did not go")
			}
			// Nothing but the number of rows limits these batches.
			full := l.tokens == 0 && l.estimate == (estimate{})
			if full && len(batch) != min(l.rows, waiting) {
				t.Fatalf("batch of %d with %d waiting", len(batch), waiting)
			}
			for _, e := range batch {
				left[e] = true
				if full && batches > limit[e] {
					t.Fatalf("left with batch %d, bound is %d", batches, limit[e])
				}
			}
			younger := 0
			for _, e := range slices.Backward(order) {
				if left[e] {
					younger++
				} else if younger > bound {
					t.Fatalf("overtaken by %d items, bound is %d", younger, bound)
				} else {
					fullest = max(fullest, float64(younger)/float64(bound))
				}
			}
			if batches < 60 {
				add(batches, rng.Intn(2*l.rows+1))
			}
		}
	}
	if fullest < 0.7 {
		t.Errorf("at most %.2f of the bound was used, the test is too weak", fullest)
	}
}

// padding serves a steady queue of mixed lengths and returns the share of
// computed tokens that is padding.
func padding(lengthAware bool, depth int) float64 {
	rng := rand.New(rand.NewSource(7))
	var queue []*entry
	real, padded := 0, 0
	for range 2000 {
		for len(queue) < depth {
			// Mostly short with a long tail.
			queue = append(queue, entries(min(256, 4+int(rng.ExpFloat64()*50)))[0])
		}
		var batch []*entry
		batch, queue = form(queue, unknown(32), lengthAware)
		longest := 0
		for _, n := range tokensOf(batch) {
			real += n
			longest = max(longest, n)
		}
		padded += longest * len(batch)
	}
	return 1 - float64(real)/float64(padded)
}

func TestLengthAwareReducesPadding(t *testing.T) {
	strict, aware := padding(false, 128), padding(true, 128)
	t.Logf("padding share with 128 waiting: strict %.3f, length-aware %.3f", strict, aware)
	if aware > strict*0.8 {
		t.Errorf("length-aware padding %.3f is not clearly below %.3f", aware, strict)
	}
}
