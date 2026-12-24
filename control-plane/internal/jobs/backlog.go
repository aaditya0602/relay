package jobs

import (
	"sync"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

// ready is a change in, or a count of, one job's claimable items.
type ready struct {
	model   string
	job     int64
	arrived time.Time
	n       int
}

// backlog counts claimable items per model and job. Changes are sums, so the
// order in which concurrent transactions apply them does not matter; a count
// may be negative for a moment when a claim is applied before the submission
// it claimed from.
type backlog struct {
	mu        sync.Mutex
	models    map[string]*modelBacklog
	journal   []ready
	recording bool
	changed   chan struct{}
}

type modelBacklog struct {
	summary core.Backlog
	jobs    map[int64]ready
}

func newBacklog() *backlog {
	return &backlog{models: map[string]*modelBacklog{}, changed: make(chan struct{}, 1)}
}

func (b *backlog) get(model string) core.Backlog {
	b.mu.Lock()
	defer b.mu.Unlock()
	if m := b.models[model]; m != nil {
		return m.summary
	}
	return core.Backlog{}
}

func (b *backlog) apply(changes []ready) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.recording {
		b.journal = append(b.journal, changes...)
	}
	b.add(changes)
}

func (b *backlog) startJournal() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.journal, b.recording = nil, true
}

// replace sets the counts to a snapshot plus the changes journalled since it.
func (b *backlog) replace(counts []ready) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.models = map[string]*modelBacklog{}
	b.add(append(counts, b.journal...))
	b.journal, b.recording = nil, false
}

func (b *backlog) add(changes []ready) {
	grew := false
	touched := map[*modelBacklog]bool{}
	for _, c := range changes {
		m := b.models[c.model]
		if m == nil {
			m = &modelBacklog{jobs: map[int64]ready{}}
			b.models[c.model] = m
		}
		grew = grew || c.n > 0
		touched[m] = true
		c.n += m.jobs[c.job].n
		if c.n == 0 {
			delete(m.jobs, c.job)
		} else {
			m.jobs[c.job] = c
		}
	}
	for m := range touched {
		m.summarise()
	}
	if grew {
		select {
		case b.changed <- struct{}{}:
		default:
		}
	}
}

func (m *modelBacklog) summarise() {
	m.summary = core.Backlog{}
	var head int64
	for seq, j := range m.jobs {
		if j.n <= 0 {
			continue
		}
		m.summary.Pending += j.n
		if head == 0 || seq < head {
			head = seq
			m.summary.HeadArrived = j.arrived
		}
	}
}
