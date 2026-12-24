package scheduler

import (
	"cmp"
	"slices"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

// Everything in this file depends only on its arguments: no clock, no locks, no
// I/O. The one side effect is that form marks the entries of its window.

// windowBatches is how many batches' worth of the oldest items length-aware
// batching may reorder among themselves. See docs/scheduling.md for the bound
// on extra waiting that follows from it.
const windowBatches = 4

// flow is one (model, class) stream that a particular worker could serve next.
// A flow without work, or one that may not run now, is not offered.
type flow struct {
	q       *queue
	class   core.Class
	head    time.Time     // arrival of the oldest item
	exec    time.Duration // expected execution time of the next batch
	tag     float64       // virtual start time, weighted policy
	ready   bool          // always true for background
	readyAt time.Time     // interactive: when the batch stops waiting for company
	urgent  time.Time     // interactive: earliest deadline
	probe   *entry        // interactive: run only this item, to learn whether the estimate still holds
}

// readyAt is the instant at which a partial interactive batch is dispatched:
// max_wait after the oldest arrival, or earlier if a deadline needs it.
func readyAt(oldest, deadline time.Time, maxWait, exec, margin time.Duration) time.Time {
	byWait, byDeadline := oldest.Add(maxWait), deadline.Add(-exec-margin)
	if byDeadline.Before(byWait) {
		return byDeadline
	}
	return byWait
}

// choose returns the index of the flow to serve now, or -1 to keep the worker
// parked. Flows are considered in policy order. An interactive batch that is
// still forming does not stop another interactive flow, but it does hold back
// any background flow ranked after it: the wait is at most max_wait, while a
// background batch started now could not be preempted. The deadline policy
// replaces that hold with the slack rule.
func choose(policy string, now time.Time, margin time.Duration, flows []flow) int {
	order := make([]int, len(flows))
	var latestStart time.Time // of the most urgent interactive item
	for i, f := range flows {
		order[i] = i
		if f.class == core.Interactive {
			if t := f.urgent.Add(-f.exec); latestStart.IsZero() || t.Before(latestStart) {
				latestStart = t
			}
		}
	}
	slices.SortStableFunc(order, func(i, j int) int {
		a, b := flows[i], flows[j]
		byClass, byHead := cmp.Compare(a.class, b.class), a.head.Compare(b.head)
		switch policy {
		case "priority":
			return cmp.Or(byClass, byHead)
		case "weighted":
			return cmp.Or(cmp.Compare(a.tag, b.tag), byClass, byHead)
		case "deadline":
			return cmp.Or(byClass, a.urgent.Compare(b.urgent), byHead)
		default: // fifo
			return cmp.Or(byHead, byClass)
		}
	})
	forming := false
	for _, i := range order {
		f := flows[i]
		switch {
		case f.class == core.Interactive:
			if f.ready {
				return i
			}
			forming = true
		case policy == "deadline":
			if latestStart.IsZero() || !now.Add(f.exec+margin).After(latestStart) {
				return i
			}
		case !forming:
			return i
		}
	}
	return -1
}

const (
	// A batch is worthwhile when its efficiency is at least this good, or this
	// close to the best on offer.
	worthwhile = 0.9
	// How many slack thresholds are tried when head items have to be given up.
	thresholds = 8
	// An item may join a batch if that costs at most this many times what
	// running it alone would. Above 1, so that a slightly wrong estimate does not
	// split up items of nearly equal length.
	joining = 1.25
)

// limits bounds what one batch may hold and how long it may take on the
// claiming worker.
type limits struct {
	rows, tokens int // tokens caps rows times longest row, 0 means no cap
	workers      int // sharing the queue
	estimate     estimate
	margin       time.Duration
	now          time.Time
}

func (l limits) slack(e *entry) float64 { return e.item.Deadline.Sub(l.now).Seconds() }

// budget is the longest predicted time, in seconds, that a batch containing e
// may take. It leaves room for the margin and the usual estimate error. An item
// too late for that is risky: it may still go, and take whatever time it has
// left. The budget is negative if e would be late even alone.
func (l limits) budget(e *entry) (seconds float64, risky bool) {
	slack, alone := l.slack(e), l.estimate.seconds(e.item.EstTokens)
	safe := (slack - l.margin.Seconds()) / l.estimate.errorFactor()
	switch {
	case alone > slack || slack <= 0:
		return -1, true
	case safe < alone:
		return slack, true
	}
	return safe, false
}

// fullRows is how many items of this length make a full batch.
func (l limits) fullRows(length int) int {
	if l.tokens == 0 {
		return l.rows
	}
	return max(1, min(l.rows, l.tokens/max(1, length)))
}

// share is the time one row costs in a full batch of this length.
func (l limits) share(length int) float64 {
	n := l.fullRows(length)
	return l.estimate.seconds(n*length) / float64(n)
}

// attempt is one way to form the next batch.
type attempt struct {
	batch, rest []*entry
	window      []*entry // entries to mark as part of the window if this attempt is used
	seconds     float64  // predicted
	// efficiency compares the time taken with the time the same rows would take
	// in full batches of the same length, so it shows whether the batch is large
	// enough. Unlike items per second it favours neither short nor long items.
	// Padding is left out on purpose: long texts are often all cut to the same
	// length and have none, so counting it would starve the short ones.
	efficiency float64
}

// form splits the waiting items, which are in the order the policy wants them
// served, into the next batch and the rest.
//
// The first item normally goes. If its deadline allows only an inefficient
// batch, and serving that would make items behind it late, the queue is
// overloaded and somebody will be late whatever happens. Then the items with
// too little slack for a worthwhile batch are passed over, so that the time goes
// to items that can still be answered.
func form(items []*entry, l limits, lengthAware bool) (batch, rest []*entry) {
	pick := l.fill(items, lengthAware, 0)
	if pick.efficiency < worthwhile && l.overloaded(pick) {
		// First choice is enough slack for a full batch of any length, which
		// puts long items at no disadvantage. That can be out of reach, so
		// lower thresholds are tried as well, from the least to the most slack.
		longest := 0
		var budgets []float64
		for _, e := range items {
			longest = max(longest, e.item.EstTokens)
			if b, _ := l.budget(e); b >= 0 {
				budgets = append(budgets, b)
			}
		}
		slices.Sort(budgets)
		tries := []attempt{l.fill(items, lengthAware, l.estimate.seconds(l.fullRows(longest)*longest))}
		for i := range thresholds {
			tries = append(tries, l.fill(items, lengthAware, budgets[len(budgets)*i/thresholds]))
		}
		best := 0.0
		for _, t := range tries {
			best = max(best, t.efficiency)
		}
		pick = tries[slices.IndexFunc(tries, func(t attempt) bool { return t.efficiency >= worthwhile*best })]
	}
	for _, e := range pick.window {
		e.inWindow = true
	}
	return pick.batch, pick.rest
}

// overloaded reports whether items left waiting would be late if a went first
// and the workers then served the rest in ideal batches, most urgent first.
func (l limits) overloaded(a attempt) bool {
	rest := slices.Clone(a.rest)
	slices.SortStableFunc(rest, func(a, b *entry) int { return a.item.Deadline.Compare(b.item.Deadline) })
	done := a.seconds
	for _, e := range rest {
		budget, _ := l.budget(e)
		if budget < 0 {
			continue
		}
		done += l.share(e.item.EstTokens) / float64(l.workers)
		if max(done, a.seconds+l.estimate.seconds(e.item.EstTokens)) > budget {
			return true
		}
	}
	return false
}

// fill forms a batch from the items whose budget is at least need.
//
// The first of them always goes. Without lengthAware the others follow in order
// until one does not fit. With it, the places go to the items closest to the
// first in length, but only within a window: the first windowBatches*rows items
// at the time the window was opened. Later arrivals wait for the next window,
// which opens when fewer than a batch of the current one are left and those have
// all found a place. Items that cannot wait for one more batch are preferred
// within a window. An item of a very different length is left for another batch
// if the padding would cost more than sharing a batch saves.
func (l limits) fill(items []*entry, lengthAware bool, need float64) attempt {
	const (
		leftover = iota
		urgent
		inWindow
	)
	type candidate struct {
		*entry
		budget         float64
		tier, distance int
	}
	var able []candidate
	inside, longest := 0, 0
	for _, e := range items {
		b, _ := l.budget(e)
		if b < 0 || b < need {
			continue
		}
		able = append(able, candidate{entry: e, budget: b})
		longest = max(longest, e.item.EstTokens)
		if e.inWindow {
			inside++
		}
	}
	if len(able) == 0 {
		return attempt{rest: items}
	}
	first, others := able[0], able[1:]
	reopen := inside < l.rows
	if lengthAware {
		if !reopen {
			others = slices.DeleteFunc(others, func(c candidate) bool { return !c.inWindow })
		} else if n := windowBatches*l.rows - 1; len(others) > n {
			others = others[:n]
		}
		next := l.estimate.seconds(min(len(able), l.fullRows(longest)) * longest)
		for i := range others {
			c := &others[i]
			distance := c.item.EstTokens - first.item.EstTokens
			c.tier, c.distance = inWindow, max(distance, -distance)
			if c.inWindow && reopen {
				c.tier, c.distance = leftover, 0
			} else if c.budget < 2*next {
				c.tier = urgent
			}
		}
		slices.SortStableFunc(others, func(a, b candidate) int {
			return cmp.Or(cmp.Compare(a.tier, b.tier), cmp.Compare(a.distance, b.distance))
		})
	}

	var a attempt
	chosen := map[*entry]bool{first.entry: true}
	longest, budget := first.item.EstTokens, first.budget
	a.seconds = l.estimate.seconds(longest)
	for _, c := range others {
		n, long, most := len(chosen)+1, max(longest, c.item.EstTokens), min(budget, c.budget)
		seconds := l.estimate.seconds(n * long)
		pays := !lengthAware || seconds-a.seconds <= joining*l.estimate.seconds(c.item.EstTokens)
		if n <= l.fullRows(long) && seconds <= most && pays {
			chosen[c.entry] = true
			longest, budget, a.seconds = long, most, seconds
		} else if !lengthAware || c.tier == leftover {
			reopen = false
			break
		}
	}
	if lengthAware && reopen {
		a.window = append(a.window, first.entry)
		for _, c := range others {
			a.window = append(a.window, c.entry)
		}
	}
	worth := 0.0
	for _, e := range items {
		if !chosen[e] {
			a.rest = append(a.rest, e)
			continue
		}
		a.batch = append(a.batch, e)
		if _, risky := l.budget(e); risky {
			worth += l.share(longest) / 2 // an even chance
		} else {
			worth += l.share(longest)
		}
	}
	a.efficiency = 1
	if a.seconds > 0 {
		a.efficiency = worth / a.seconds
	}
	return a
}
