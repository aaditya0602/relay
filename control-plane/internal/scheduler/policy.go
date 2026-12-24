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
	exec    time.Duration // expected execution time of one batch
	tag     float64       // virtual start time, weighted policy
	ready   bool          // always true for background
	readyAt time.Time     // interactive: when the batch stops waiting for company
	urgent  time.Time     // interactive: earliest deadline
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

// form splits the waiting items, which are in the order the policy wants them
// served, into the next batch of up to n and the rest.
//
// The first item always goes. With lengthAware the other places go to the items
// closest to it in length, but only within a window: the first windowBatches*n
// items at the time the window was opened. Later arrivals wait for the next
// window, which opens when fewer than n items of the current one are left;
// those go first. Items due before urgentBefore are preferred within a window.
func form(items []*entry, n int, lengthAware bool, urgentBefore time.Time) (batch, rest []*entry) {
	if len(items) <= n {
		return items, nil
	}
	if !lengthAware {
		return items[:n:n], items[n:]
	}
	const (
		leftover = iota
		urgent
		inWindow
		outside
	)
	inside := 0
	for _, e := range items {
		if e.inWindow {
			inside++
		}
	}
	reopen := inside < n
	type candidate struct {
		e              *entry
		tier, distance int
	}
	order := make([]candidate, 0, len(items)-1)
	for i, e := range items {
		c := candidate{e: e, tier: outside, distance: e.item.EstTokens - items[0].item.EstTokens}
		c.distance = max(c.distance, -c.distance)
		switch {
		case e.inWindow && reopen:
			c.tier = leftover
		case e.inWindow || reopen && i < windowBatches*n:
			e.inWindow = true
			c.tier = inWindow
			if e.item.Deadline.Before(urgentBefore) {
				c.tier = urgent
			}
		}
		if i > 0 {
			order = append(order, c)
		}
	}
	slices.SortStableFunc(order, func(a, b candidate) int {
		return cmp.Or(cmp.Compare(a.tier, b.tier), cmp.Compare(a.distance, b.distance))
	})
	batch = append(make([]*entry, 0, n), items[0])
	for _, c := range order[:n-1] {
		batch = append(batch, c.e)
	}
	rest = make([]*entry, 0, len(items)-n)
	for _, e := range items {
		if !slices.Contains(batch, e) {
			rest = append(rest, e)
		}
	}
	return batch, rest
}
