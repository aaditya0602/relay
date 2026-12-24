package scheduler

import (
	"fmt"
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

func TestForm(t *testing.T) {
	check := func(name string, items []*entry, lengthAware bool, batch, rest []int) {
		t.Helper()
		b, r := form(items, 3, lengthAware, at(0))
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
	b, rest := form(items, 3, true, at(0))
	if got := tokensOf(b); !slices.Equal(got, []int{10, 12, 14}) {
		t.Errorf("window: batch %v", got)
	}
	// Two items of the old window are left: both go, and one from the new window.
	b, _ = form(append(rest[7:9:9], rest[9:]...), 3, true, at(0))
	if got := tokensOf(b); !slices.Equal(got, []int{200, 200, 10}) {
		t.Errorf("reopened window: batch %v", got)
	}
	items = mixed()
	items[3].item.Deadline = at(-1)
	check("urgent", items, true, []int{10, 210, 9}, []int{200, 12, 11})
	// When everything is urgent, urgency says nothing and length decides.
	items = mixed()
	for _, e := range items {
		e.item.Deadline = at(-1)
	}
	check("all urgent", items, true, []int{10, 9, 11}, []int{200, 12, 210})
}

// An item with k items ahead of it leaves no later than batch k/n + 1 + windowBatches.
func TestFormWaitingBound(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	tightest := windowBatches
	for range 300 {
		n := 1 + rng.Intn(16)
		var queue []*entry
		limit := map[*entry]int{}
		add := func(batches, count int) {
			for range count {
				e := entries(1 + rng.Intn(256))[0]
				if rng.Intn(4) == 0 {
					e.item.Deadline = at(-1)
				}
				limit[e] = batches + len(queue)/n + 1 + windowBatches
				queue = append(queue, e)
			}
		}
		add(0, rng.Intn(200))
		for batches := 1; len(queue) > 0; batches++ {
			head := queue[0]
			var batch []*entry
			size := min(n, len(queue))
			batch, queue = form(queue, n, true, at(0))
			if len(batch) != size || batch[0] != head {
				t.Fatalf("batch of %d items without the oldest, want %d", len(batch), size)
			}
			for _, e := range batch {
				if batches > limit[e] {
					t.Fatalf("n=%d: left with batch %d, bound is %d", n, batches, limit[e])
				}
				tightest = min(tightest, limit[e]-batches)
			}
			if batches < 60 {
				add(batches, rng.Intn(2*n+1))
			}
		}
	}
	if tightest > 1 {
		t.Errorf("no item came within a batch of its bound, the test is too weak")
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
		batch, queue = form(queue, 32, lengthAware, at(0))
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
