package scheduler

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func learn(f *fit, n int, size func(i int) int, seconds func(tokens int) float64) {
	for i := range n {
		tokens := size(i)
		f.add(tokens, time.Duration(seconds(tokens)*float64(time.Second)), t0)
	}
}

func near(t *testing.T, what string, got, want, tolerance float64) {
	t.Helper()
	if math.Abs(got-want) > tolerance*want {
		t.Errorf("%s: %.4f, want %.4f", what, got, want)
	}
}

func TestFit(t *testing.T) {
	mixed := func(i int) int { return []int{20, 4000, 300, 1500, 60}[i%5] }
	if e := new(fit).estimate(); e.seconds(1000) != 0 {
		t.Error("a prediction without data")
	}
	t.Run("fixed and proportional parts", func(t *testing.T) {
		var f fit
		learn(&f, 30, mixed, func(n int) float64 { return 0.8 + 0.0002*float64(n) })
		near(t, "small", f.estimate().seconds(1), 0.8, 0.05)
		near(t, "large", f.estimate().seconds(8000), 2.4, 0.05)
		if f.estimate().errorFactor() > 1.1 {
			t.Errorf("error factor %.2f without noise", f.estimate().errorFactor())
		}
	})
	t.Run("equal sizes leave both directions open", func(t *testing.T) {
		var f fit
		learn(&f, 10, func(int) int { return 1000 }, func(int) float64 { return 1 })
		near(t, "same size", f.estimate().seconds(1000), 1, 0.01)
		near(t, "a tenth", f.estimate().seconds(100), 0.1, 0.01)
		near(t, "ten times", f.estimate().seconds(10000), 1, 0.01)
	})
	t.Run("noise", func(t *testing.T) {
		var f fit
		rng := rand.New(rand.NewSource(1))
		learn(&f, 200, mixed, func(n int) float64 {
			return (0.1 + 0.001*float64(n)) * math.Exp(0.3*rng.NormFloat64())
		})
		near(t, "large", f.estimate().seconds(4000), 4.1, 0.3)
		if got := f.estimate().errorFactor(); got < 1.15 || got > 1.6 {
			t.Errorf("error factor %.2f", got)
		}
	})
	t.Run("one stall", func(t *testing.T) {
		var f fit
		work := func(n int) float64 { return 0.001 * float64(n) }
		learn(&f, 20, mixed, work)
		f.add(1000, time.Hour, t0)
		if got := f.estimate().seconds(1000); got > maxSurprise {
			t.Errorf("a stall raised the estimate from 1 to %.1f", got)
		}
		learn(&f, 5, mixed, work)
		near(t, "five batches later", f.estimate().seconds(1000), 1, 0.3)
	})
	for _, factor := range []float64{3, 1.0 / 3} {
		var f fit
		learn(&f, 50, mixed, func(n int) float64 { return 0.001 * float64(n) })
		learn(&f, 4, mixed, func(n int) float64 { return factor * 0.001 * float64(n) })
		near(t, "after a change of speed", f.estimate().seconds(1000), factor, 0.25)
	}
}
