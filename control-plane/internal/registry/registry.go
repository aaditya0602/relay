// Package registry tracks which workers are alive and what they serve.
package registry

import (
	"cmp"
	"context"
	"slices"
	"sync"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

// Worker statuses reported by heartbeats.
const (
	Available = "available"
	Running   = "running"
	Draining  = "draining"
	Offline   = "offline"
)

type Model struct {
	Name     string `json:"name"`
	Revision string `json:"revision"`
	Kind     string `json:"kind"`
}

type Worker struct {
	ID            string
	Models        []Model
	Device        string
	Runtime       string
	Status        string
	BatchID       string
	LastHeartbeat time.Time
	CPUPercent    float64
	RSSBytes      uint64
}

type Registry struct {
	mu           sync.RWMutex
	workers      map[string]Worker
	offlineAfter time.Duration
	m            *metrics.Metrics
	now          func() time.Time
}

func New(cfg config.Leases, m *metrics.Metrics) *Registry {
	r := &Registry{
		workers:      map[string]Worker{},
		offlineAfter: config.MS(cfg.OfflineAfterMS),
		m:            m,
		now:          time.Now,
	}
	r.gauges()
	return r
}

// Register adds w, replacing any worker with the same id.
func (r *Registry) Register(w Worker) {
	w.Models = slices.Clone(w.Models)
	r.mu.Lock()
	defer r.mu.Unlock()
	w.Status, w.BatchID, w.LastHeartbeat = Available, "", r.now()
	r.workers[w.ID] = w
	r.gauges()
}

// Heartbeat records a worker's state. An offline status removes the worker.
func (r *Registry) Heartbeat(id, status, batchID string, cpu float64, rss uint64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	w, ok := r.workers[id]
	if !ok {
		return core.ErrUnknownWorker
	}
	if status == Offline {
		delete(r.workers, id)
	} else {
		w.Status, w.BatchID, w.CPUPercent, w.RSSBytes, w.LastHeartbeat = status, batchID, cpu, rss, r.now()
		r.workers[id] = w
	}
	r.gauges()
	return nil
}

func (r *Registry) Get(id string) (Worker, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	w, ok := r.workers[id]
	w.Models = slices.Clone(w.Models)
	return w, ok
}

// Models returns the names of the models a worker serves.
func (r *Registry) Models(id string) ([]string, bool) {
	w, ok := r.Get(id)
	names := make([]string, len(w.Models))
	for i, m := range w.Models {
		names[i] = m.Name
	}
	return names, ok
}

// List returns a snapshot sorted by id.
func (r *Registry) List() []Worker {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]Worker, 0, len(r.workers))
	for _, w := range r.workers {
		w.Models = slices.Clone(w.Models)
		out = append(out, w)
	}
	slices.SortFunc(out, func(a, b Worker) int { return cmp.Compare(a.ID, b.ID) })
	return out
}

// LiveWorkers counts workers able to take new work for model.
func (r *Registry) LiveWorkers(model string) int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	n := 0
	for _, w := range r.workers {
		if w.Status != Draining && w.Status != Offline &&
			slices.ContainsFunc(w.Models, func(m Model) bool { return m.Name == model }) {
			n++
		}
	}
	return n
}

// Sweep removes workers that have gone silent and returns their ids.
func (r *Registry) Sweep() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var lost []string
	for id, w := range r.workers {
		if r.now().Sub(w.LastHeartbeat) > r.offlineAfter {
			delete(r.workers, id)
			lost = append(lost, id)
		}
	}
	if len(lost) > 0 {
		r.m.WorkersLost.Add(float64(len(lost)))
		r.gauges()
	}
	return lost
}

// Run sweeps until ctx ends. onLost is called without the registry lock held.
func (r *Registry) Run(ctx context.Context, onLost func(workerID string)) {
	t := time.NewTicker(max(r.offlineAfter/4, time.Millisecond))
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			for _, id := range r.Sweep() {
				onLost(id)
			}
		}
	}
}

// gauges must be called with the write lock held.
func (r *Registry) gauges() {
	n := map[string]int{Available: 0, Running: 0, Draining: 0, Offline: 0}
	for _, w := range r.workers {
		n[w.Status]++
	}
	for status, c := range n {
		r.m.Workers.WithLabelValues(status).Set(float64(c))
	}
}
