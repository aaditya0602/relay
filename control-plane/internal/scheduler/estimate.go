package scheduler

import (
	"math"
	"time"
)

// line is seconds = fixed + perToken*tokens.
type line struct{ fixed, perToken float64 }

func (l line) seconds(tokens int) float64 { return l.fixed + l.perToken*float64(tokens) }

// estimate predicts the execution time of a batch in seconds from its padded
// size, rows times longest row in estimated tokens. The zero value predicts
// nothing and therefore objects to nothing.
//
// The two lines are the smallest and the largest fixed part that the data
// allow. The lower one counts at every size: when it is not yet clear whether
// larger or smaller batches would pay off, the estimate is hopeful in both
// directions. Trying settles the question, while an estimate that forbids
// trying would never be corrected.
type estimate struct {
	low, high line
	miss      float64 // typical error, as the logarithm of actual over predicted
}

func (e estimate) seconds(tokens int) float64 {
	return min(e.low.seconds(tokens), e.high.seconds(tokens))
}

// errorFactor is how much longer than predicted a batch commonly takes.
func (e estimate) errorFactor() float64 { return math.Exp(e.miss) }

// cautious is a duration that a batch of this size will rarely exceed by much.
func (e estimate) cautious(tokens int) time.Duration {
	return time.Duration(e.seconds(tokens) * e.errorFactor() * float64(time.Second))
}

const (
	// The weight a past batch keeps with each new one. When a batch takes less
	// than half or more than twice its prediction the past says little, and even
	// less if it was fast: a stall can make a batch slow, but nothing makes
	// it faster than the hardware. Then the weight is also no larger than actual
	// over predicted, so that even an absurd estimate is gone after a few batches.
	forget     = 0.85
	forgetSlow = 0.3
	forgetFast = 0.1
	// One batch never counts as more than this many times its prediction, so a
	// single stall cannot dominate the estimate.
	maxSurprise = 4
	// The error assumed for the first batch, which had no prediction.
	firstMiss = 0.2
)

// fit learns an estimate from completed batches: least squares on the relative
// error with exponentially fading weights. Dividing seconds = fixed +
// perToken*tokens by tokens gives a line in u = 1/tokens.
type fit struct {
	weight, u, v, uu, uv float64 // weighted sums, v = seconds/tokens
	miss                 float64 // weighted sum of |log(actual/predicted)|
	updated              time.Time
}

// lines returns the best fit between the lines with the smallest and the largest
// plausible fixed part, one standard error away.
func (f *fit) lines() (low, best, high line) {
	u, v := f.u/f.weight, f.v/f.weight
	fixed, unsure := 0.0, math.Inf(1)
	if variance := f.uu/f.weight - u*u; variance > 1e-9*u*u {
		fixed = (f.uv/f.weight - u*v) / variance
		unsure = f.miss / f.weight * v / math.Sqrt(variance*f.weight)
	}
	through := func(fixed float64) line {
		fixed = min(max(fixed, 0), v/u) // neither part can be negative
		return line{fixed, v - fixed*u}
	}
	return through(fixed - unsure), through(fixed), through(fixed + unsure)
}

func (f *fit) estimate() estimate {
	if f.weight == 0 {
		return estimate{}
	}
	low, _, high := f.lines()
	return estimate{low, high, f.miss / f.weight}
}

func (f *fit) add(tokens int, took time.Duration, now time.Time) {
	seconds, keep, miss := took.Seconds(), forget, firstMiss
	predicted := 0.0
	if f.weight > 0 {
		_, best, _ := f.lines()
		predicted = best.seconds(tokens)
	}
	if predicted > 0 {
		seconds = min(seconds, maxSurprise*predicted)
		miss = math.Abs(math.Log(max(seconds/predicted, 1.0/maxSurprise)))
		if seconds > 2*predicted {
			keep = forgetSlow
		} else if seconds < predicted/2 {
			keep = min(forgetFast, seconds/predicted)
		}
	}
	u := 1 / float64(max(tokens, 1))
	v := seconds * u
	f.miss = keep*f.miss + miss
	f.weight = keep*f.weight + 1
	f.u = keep*f.u + u
	f.v = keep*f.v + v
	f.uu = keep*f.uu + u*u
	f.uv = keep*f.uv + u*v
	f.updated = now
}
