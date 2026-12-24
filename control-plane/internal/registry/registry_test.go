package registry

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

func setup() (*Registry, *metrics.Metrics, *time.Time) {
	m := metrics.New(prometheus.NewRegistry())
	r := New(config.Leases{OfflineAfterMS: 6000}, m)
	now := time.Unix(1000, 0)
	r.now = func() time.Time { return now }
	return r, m, &now
}

func worker(id string, models ...string) Worker {
	w := Worker{ID: id}
	for _, n := range models {
		w.Models = append(w.Models, Model{Name: n})
	}
	return w
}

func gauge(m *metrics.Metrics, status string) float64 {
	return testutil.ToFloat64(m.Workers.WithLabelValues(status))
}

func TestLifecycle(t *testing.T) {
	r, m, now := setup()
	if err := r.Heartbeat("a", Running, "", 0, 0); !errors.Is(err, core.ErrUnknownWorker) {
		t.Fatalf("unknown heartbeat: %v", err)
	}
	r.Register(worker("b", "minilm"))
	r.Register(worker("a", "minilm", "sst2"))
	if l := r.List(); len(l) != 2 || l[0].ID != "a" {
		t.Fatalf("list %v", l)
	}
	if names, ok := r.Models("a"); !ok || !slices.Equal(names, []string{"minilm", "sst2"}) {
		t.Fatalf("models %v %v", names, ok)
	}
	if err := r.Heartbeat("a", Draining, "b-1", 5, 7); err != nil {
		t.Fatal(err)
	}
	if w, _ := r.Get("a"); w.BatchID != "b-1" || w.CPUPercent != 5 || w.RSSBytes != 7 {
		t.Fatalf("get %+v", w)
	}
	if r.LiveWorkers("minilm") != 1 || r.LiveWorkers("sst2") != 0 {
		t.Fatal("draining worker counted as live")
	}
	if gauge(m, Draining) != 1 || gauge(m, Available) != 1 {
		t.Fatal("gauges")
	}
	if err := r.Heartbeat("b", Offline, "", 0, 0); err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Get("b"); ok || testutil.ToFloat64(m.WorkersLost) != 0 {
		t.Fatal("clean offline must remove without counting a loss")
	}

	*now = now.Add(6 * time.Second)
	if lost := r.Sweep(); len(lost) != 0 {
		t.Fatalf("expired early: %v", lost)
	}
	*now = now.Add(time.Millisecond)
	if lost := r.Sweep(); !slices.Equal(lost, []string{"a"}) {
		t.Fatalf("lost %v", lost)
	}
	if testutil.ToFloat64(m.WorkersLost) != 1 || gauge(m, Draining) != 0 {
		t.Fatal("loss metrics")
	}

	r.Register(worker("a", "sst2"))
	if w, ok := r.Get("a"); !ok || w.Status != Available || w.BatchID != "" {
		t.Fatalf("re-register %+v", w)
	}
	r.Register(worker("a", "minilm"))
	if r.LiveWorkers("sst2") != 0 || r.LiveWorkers("minilm") != 1 || gauge(m, Available) != 1 {
		t.Fatal("register must replace")
	}
}

func TestRunReportsLost(t *testing.T) {
	r := New(config.Leases{OfflineAfterMS: 4}, metrics.New(prometheus.NewRegistry()))
	r.Register(worker("a"))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	lost := make(chan string, 1)
	go r.Run(ctx, func(id string) { lost <- id })
	select {
	case id := <-lost:
		if id != "a" {
			t.Fatal(id)
		}
	case <-ctx.Done():
		t.Fatal("never swept")
	}
}

func TestConcurrent(t *testing.T) {
	r, _, _ := setup()
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			id := fmt.Sprintf("w%d", i%4)
			for range 200 {
				r.Register(worker(id, "minilm"))
				_ = r.Heartbeat(id, Running, "b", 1, 1)
				r.LiveWorkers("minilm")
				r.List()
				r.Models(id)
				r.Sweep()
				_ = r.Heartbeat(id, Offline, "", 0, 0)
			}
		})
	}
	wg.Wait()
	if n := len(r.List()); n != 0 {
		t.Fatalf("%d left", n)
	}
}
