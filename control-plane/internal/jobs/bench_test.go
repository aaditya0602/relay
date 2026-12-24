package jobs

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

const benchItems = 100_000

func reportLatency(b *testing.B, name string, d []time.Duration) {
	slices.Sort(d)
	ms := func(q int) float64 { return float64(d[(len(d)-1)*q/100].Microseconds()) / 1000 }
	b.ReportMetric(ms(50), name+"-p50-ms")
	b.ReportMetric(ms(99), name+"-p99-ms")
}

func BenchmarkCreate100k(b *testing.B) {
	s := newStore(b)
	n := newJob("c", inputs(benchItems))
	for b.Loop() {
		create(b, s, n)
	}
}

func BenchmarkCancel100k(b *testing.B) {
	s := newStore(b)
	n := newJob("c", inputs(benchItems))
	for b.Loop() {
		b.StopTimer()
		job := create(b, s, n)
		b.StartTimer()
		if _, err := s.Cancel(b.Context(), "c", job.ID); err != nil {
			b.Fatal(err)
		}
	}
}

// Claims and completes batches of 32 while at least 100,000 items are queued
// and, in the second case, 300,000 finished ones share the table.
func BenchmarkClaimComplete(b *testing.B) {
	for _, finished := range []int{0, 300_000} {
		b.Run(fmt.Sprintf("finished=%d", finished), func(b *testing.B) {
			s := newStore(b)
			tokens := make([]int, benchItems)
			for i := range tokens {
				tokens[i] = 5 + i*7919%250
			}
			n := newJob("c", inputs(benchItems), tokens...)
			for range finished / benchItems {
				create(b, s, n)
			}
			exec(b, s, `UPDATE job_items SET state = 'COMPLETED'`)
			exec(b, s, `UPDATE jobs SET state = 'COMPLETED', completed = total, finished_at = now()`)
			if err := s.reconcile(b.Context()); err != nil {
				b.Fatal(err)
			}
			var claims, completes []time.Duration
			for i := 0; b.Loop(); i++ {
				if s.Backlog(model).Pending < benchItems {
					b.StopTimer()
					create(b, s, n)
					b.StartTimer()
				}
				c := claimOf("w", fmt.Sprint(i), 32)
				c.LengthAware = true
				start := time.Now()
				items := claim(b, s, c, 32)
				claims = append(claims, time.Since(start))

				r := core.BatchReport{WorkerID: "w", BatchID: c.BatchID, ModelRevision: "r"}
				for _, item := range items {
					r.Results = append(r.Results, core.ItemResult{ItemID: item.ID, Vector: make([]float32, 384)})
				}
				start = time.Now()
				complete(b, s, r, 32, 0)
				completes = append(completes, time.Since(start))
			}
			reportLatency(b, "claim", claims)
			reportLatency(b, "complete", completes)
		})
	}
}
