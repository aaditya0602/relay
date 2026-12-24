package jobs

import (
	"cmp"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
)

// claimWindow bounds how many of the oldest claimable items a claim considers.
const claimWindow = 512

const (
	reasonError        = "error"
	reasonWorkerLost   = "worker_lost"
	reasonLeaseExpired = "lease_expired"
)

func itemID(job int64, idx int) string { return fmt.Sprintf("%d-%d", job, idx) }

func (s *Store) Backlog(model string) core.Backlog { return s.backlog.get(model) }

func (s *Store) Changed() <-chan struct{} { return s.backlog.changed }

type candidate struct {
	job       int64
	idx       int
	estTokens int
	attempts  int
}

func (s *Store) ClaimBatch(ctx context.Context, c core.BackgroundClaim) ([]core.Item, error) {
	mu, _ := s.claiming.LoadOrStore(c.Model, &sync.Mutex{})
	mu.(*sync.Mutex).Lock()
	defer mu.(*sync.Mutex).Unlock()

	var items []core.Item
	err := s.inTx(ctx, func(tx pgx.Tx, fx *effects) error {
		items = nil
		rows, err := tx.Query(ctx, `
			SELECT job_seq, idx, est_tokens, attempts FROM job_items
			WHERE model = $1 AND state = 'QUEUED' AND next_attempt_at IS NULL
			ORDER BY job_seq, idx LIMIT $2`, c.Model, max(claimWindow, c.MaxItems))
		if err != nil {
			return err
		}
		window, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (w candidate, err error) {
			return w, r.Scan(&w.job, &w.idx, &w.estTokens, &w.attempts)
		})
		if err != nil || len(window) == 0 {
			return err
		}
		var jobs []int64
		var idxs []int
		for _, w := range choose(window, c, s.leases.MaxAttempts) {
			jobs, idxs = append(jobs, w.job), append(idxs, w.idx)
		}
		// The state is checked outside the locking step on purpose. With the check
		// inside, the planner reads the whole claimable index whenever a large
		// job is newer than the table's statistics.
		rows, err = tx.Query(ctx, `
			WITH picked AS MATERIALIZED (
				SELECT i.job_seq, i.idx, i.state, i.next_attempt_at FROM job_items i
				JOIN unnest($1::bigint[], $2::int[]) AS u(job_seq, idx) USING (job_seq, idx)
				FOR UPDATE OF i SKIP LOCKED),
			claimed AS (
				UPDATE job_items i SET state = 'RUNNING', attempts = i.attempts + 1,
					batch_id = $3, worker_id = $4, claimed_at = now(), lease_until = now() + $5::interval
				FROM picked p
				WHERE i.job_seq = p.job_seq AND i.idx = p.idx
					AND p.state = 'QUEUED' AND p.next_attempt_at IS NULL
				RETURNING i.*)
			SELECT c.job_seq, c.idx, c.input, c.est_tokens, c.attempts, j.client_id, j.created_at, j.state
			FROM claimed c JOIN jobs j ON j.seq = c.job_seq`,
			jobs, idxs, c.BatchID, c.WorkerID, c.Lease)
		if err != nil {
			return err
		}
		type claimed struct {
			candidate
			item  core.Item
			state core.JobState
		}
		got, err := pgx.CollectRows(rows, func(r pgx.CollectableRow) (claimed, error) {
			g := claimed{item: core.Item{Model: c.Model, Class: core.Background}}
			var input []byte
			err := r.Scan(&g.job, &g.idx, &input, &g.item.EstTokens, &g.item.Attempts,
				&g.item.ClientID, &g.item.Arrived, &g.state)
			g.item.ID, g.item.Input = itemID(g.job, g.idx), string(input)
			return g, err
		})
		if err != nil {
			return err
		}
		slices.SortFunc(got, func(a, b claimed) int {
			return cmp.Or(cmp.Compare(a.job, b.job), cmp.Compare(a.idx, b.idx))
		})
		started := int64(0)
		for _, g := range got {
			items = append(items, g.item)
			fx.ready = append(fx.ready, ready{c.Model, g.job, g.item.Arrived, -1})
			if g.state == core.JobQueued && g.job != started {
				started = g.job
				if _, err := tx.Exec(ctx, `UPDATE jobs SET state = 'RUNNING', started_at = now()
					WHERE seq = $1 AND state = 'QUEUED'`, g.job); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return items, nil
}

// choose picks a batch from a window of claimable items in queue order.
//
// An item on its last attempt runs alone: whatever made it fail before, it can
// then only exhaust its own attempts and not those of its neighbours.
func choose(window []candidate, c core.BackgroundClaim, maxAttempts int) []candidate {
	last := func(w candidate) bool { return maxAttempts > 1 && w.attempts >= maxAttempts-1 }
	anchor := window[0]
	if last(anchor) {
		return window[:1]
	}
	rest := slices.DeleteFunc(slices.Clone(window[1:]), last)
	if c.LengthAware {
		distance := func(w candidate) int { return max(w.estTokens-anchor.estTokens, anchor.estTokens-w.estTokens) }
		slices.SortStableFunc(rest, func(a, b candidate) int { return cmp.Compare(distance(a), distance(b)) })
	}
	batch, tokens := []candidate{anchor}, anchor.estTokens
	for _, w := range rest {
		if len(batch) >= c.MaxItems || tokens+w.estTokens > c.MaxTokens {
			break
		}
		batch, tokens = append(batch, w), tokens+w.estTokens
	}
	return batch
}

// held is a leased item whose row the current transaction has locked.
type held struct {
	job      int64
	idx      int
	attempts int
	model    string
	arrived  time.Time
}

// lockLeased locks the running items that match where, in lock order. Under
// READ COMMITTED the condition is checked again after waiting for a lock, so an
// item that another transaction has just finished is not returned.
func lockLeased(ctx context.Context, tx pgx.Tx, where, lock string, args ...any) ([]held, error) {
	rows, err := tx.Query(ctx, `
		SELECT i.job_seq, i.idx, i.attempts, i.model, (SELECT created_at FROM jobs WHERE seq = i.job_seq)
		FROM job_items i WHERE i.state = 'RUNNING' AND `+where+`
		ORDER BY i.job_seq, i.idx `+lock, args...)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(r pgx.CollectableRow) (h held, err error) {
		return h, r.Scan(&h.job, &h.idx, &h.attempts, &h.model, &h.arrived)
	})
}

func (s *Store) CompleteBatch(ctx context.Context, r core.BatchReport) (accepted, stale int, err error) {
	results := make(map[string]core.ItemResult, len(r.Results))
	for _, res := range r.Results {
		if res.Vector == nil && res.Label == "" && res.Err == nil {
			res.Err = &core.ItemError{Code: "empty_result", Message: "the worker reported no result", Retryable: true}
		}
		results[res.ItemID] = res
	}
	err = s.inTx(ctx, func(tx pgx.Tx, fx *effects) error {
		items, err := lockLeased(ctx, tx, `i.batch_id = $1 AND i.worker_id = $2`, `FOR UPDATE`, r.BatchID, r.WorkerID)
		if err != nil {
			return err
		}
		accepted = 0
		if err := s.settle(ctx, tx, fx, items, reasonError, r.ModelRevision, func(h held) core.ItemResult {
			res, ok := results[itemID(h.job, h.idx)]
			if !ok {
				return core.ItemResult{Err: &core.ItemError{
					Code: "missing_result", Message: "the worker did not report this item", Retryable: true}}
			}
			accepted++
			return res
		}); err != nil {
			return err
		}
		stale = len(r.Results) - accepted
		if stale > 0 {
			return s.countStale(ctx, tx, fx, r, stale)
		}
		return nil
	})
	if err != nil {
		return 0, 0, err
	}
	return accepted, stale, nil
}

// countStale looks up the model the late report was for. A report for a batch
// this store never issued is not counted.
func (s *Store) countStale(ctx context.Context, tx pgx.Tx, fx *effects, r core.BatchReport, n int) error {
	var job int64
	if _, err := fmt.Sscanf(r.Results[0].ItemID, "%d-", &job); err != nil {
		return nil
	}
	var model string
	err := tx.QueryRow(ctx, `SELECT model FROM jobs WHERE seq = $1`, job).Scan(&model)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil
	}
	fx.after = append(fx.after, func() {
		s.metrics.Items.WithLabelValues(model, core.Background.String(), "stale").Add(float64(n))
	})
	return err
}

// FailBatch does nothing when the worker no longer holds the batch, so a
// repeated report is harmless.
func (s *Store) FailBatch(ctx context.Context, workerID, batchID string, cause core.ItemError) error {
	return s.endLeases(ctx, reasonError, cause, `i.batch_id = $1 AND i.worker_id = $2`, `FOR UPDATE`, batchID, workerID)
}

func (s *Store) ReleaseWorker(ctx context.Context, workerID string) error {
	return s.endLeases(ctx, reasonWorkerLost, core.ItemError{
		Code: reasonWorkerLost, Message: "the worker disappeared while running this item", Retryable: true,
	}, `i.worker_id = $1`, `FOR UPDATE`, workerID)
}

// reap skips locked items: someone is completing or cancelling them right now.
func (s *Store) reap(ctx context.Context) error {
	return s.endLeases(ctx, reasonLeaseExpired, core.ItemError{
		Code: reasonLeaseExpired, Message: "the lease ran out before the worker reported a result", Retryable: true,
	}, `i.lease_until < now()`, `FOR UPDATE SKIP LOCKED`)
}

func (s *Store) endLeases(ctx context.Context, reason string, cause core.ItemError, where, lock string, args ...any) error {
	return s.inTx(ctx, func(tx pgx.Tx, fx *effects) error {
		items, err := lockLeased(ctx, tx, where, lock, args...)
		if err != nil {
			return err
		}
		return s.settle(ctx, tx, fx, items, reason, "", func(held) core.ItemResult {
			return core.ItemResult{Err: &cause}
		})
	})
}

func (s *Store) RenewLease(ctx context.Context, workerID, batchID string, lease time.Duration) error {
	return s.inTx(ctx, func(tx pgx.Tx, _ *effects) error {
		tag, err := tx.Exec(ctx, `
			WITH leased AS MATERIALIZED (
				SELECT job_seq, idx FROM job_items
				WHERE state = 'RUNNING' AND batch_id = $1 AND worker_id = $2
				ORDER BY job_seq, idx FOR UPDATE)
			UPDATE job_items i SET lease_until = least(now() + $3::interval, i.claimed_at + $4::interval)
			FROM leased l WHERE i.job_seq = l.job_seq AND i.idx = l.idx`,
			batchID, workerID, lease, config.MS(s.leases.MaxBatchMS))
		if err == nil && tag.RowsAffected() == 0 {
			return core.ErrNotFound
		}
		return err
	})
}

// settle ends the leases on items: each one is finished with its outcome, or
// queued again if the outcome is a retryable error and attempts remain. Errors
// reported by a worker wait out a backoff; a lost lease is retried at once.
func (s *Store) settle(ctx context.Context, tx pgx.Tx, fx *effects, items []held, reason, revision string,
	outcome func(held) core.ItemResult) error {
	if len(items) == 0 {
		return nil
	}
	type tally struct{ completed, failed int }
	var (
		jobs, doneJobs []int64
		idxs, doneIdxs []int
		states         []string
		delays         []*time.Duration
		vectors        [][]byte
		labels         []*string
		scores         []*float32
		failures       []*string
		tallies        = map[int64]tally{}
		wakes          = map[time.Duration]bool{}
	)
	for _, h := range items {
		res := outcome(h)
		jobs, idxs = append(jobs, h.job), append(idxs, h.idx)

		if res.Err != nil && res.Err.Retryable && h.attempts < s.leases.MaxAttempts {
			states = append(states, "QUEUED")
			fx.after = append(fx.after, s.metrics.Retries.WithLabelValues(h.model, core.Background.String(), reason).Inc)
			if reason != reasonError {
				delays = append(delays, nil)
				fx.ready = append(fx.ready, ready{h.model, h.job, h.arrived, 1})
				continue
			}
			delay := config.MS(s.leases.RetryBackoffMS) << min(h.attempts-1, 10)
			delays = append(delays, &delay)
			wakes[delay] = true
			continue
		}

		var vector []byte
		var label, failure *string
		var score *float32
		t, state, metric := tallies[h.job], "COMPLETED", "ok"
		switch {
		case res.Err != nil:
			t.failed++
			state, metric = "FAILED", "failed"
			b, err := json.Marshal(res.Err)
			if err != nil {
				return err
			}
			text := string(b)
			failure = &text
		case res.Vector != nil:
			t.completed++
			var err error
			if vector, err = binary.Append([]byte{}, binary.LittleEndian, res.Vector); err != nil {
				return err
			}
		default:
			t.completed++
			label, score = &res.Label, &res.Score
		}
		tallies[h.job] = t
		states, delays = append(states, state), append(delays, nil)
		doneJobs, doneIdxs = append(doneJobs, h.job), append(doneIdxs, h.idx)
		vectors, labels = append(vectors, vector), append(labels, label)
		scores, failures = append(scores, score), append(failures, failure)
		fx.after = append(fx.after, s.metrics.Items.WithLabelValues(h.model, core.Background.String(), metric).Inc)
	}

	var b pgx.Batch
	b.Queue(`UPDATE job_items i SET state = u.state, next_attempt_at = now() + u.delay
		FROM unnest($1::bigint[], $2::int[], $3::text[], $4::interval[]) AS u(job_seq, idx, state, delay)
		WHERE i.job_seq = u.job_seq AND i.idx = u.idx`, jobs, idxs, states, delays)
	if len(doneJobs) > 0 {
		b.Queue(`INSERT INTO results (job_seq, idx, model_revision, vector, label, score, error)
			SELECT job_seq, idx, $3, vector, label, score, error::json
			FROM unnest($1::bigint[], $2::int[], $4::bytea[], $5::text[], $6::real[], $7::text[])
				AS u(job_seq, idx, vector, label, score, error)`,
			doneJobs, doneIdxs, revision, vectors, labels, scores, failures)
	}
	for _, job := range slices.Sorted(maps.Keys(tallies)) {
		t := tallies[job]
		b.Queue(`UPDATE jobs SET completed = completed + $2, failed = failed + $3,
				state = CASE WHEN completed + failed + $2 + $3 < total THEN state
					WHEN completed + $2 > 0 THEN 'COMPLETED' ELSE 'FAILED' END,
				finished_at = CASE WHEN completed + failed + $2 + $3 = total THEN now() END
			WHERE seq = $1 RETURNING state, finished_at IS NOT NULL`, job, t.completed, t.failed).
			QueryRow(func(row pgx.Row) error {
				var state string
				var finished bool
				err := row.Scan(&state, &finished)
				if finished {
					fx.after = append(fx.after, s.metrics.JobsFinished.WithLabelValues(state).Inc)
				}
				return err
			})
	}
	fx.after = append(fx.after, func() {
		for delay := range wakes {
			time.AfterFunc(delay, func() {
				select {
				case s.due <- struct{}{}:
				default:
				}
			})
		}
	})
	return tx.SendBatch(ctx, &b).Close()
}

// promote makes retries whose backoff has passed claimable.
func (s *Store) promote(ctx context.Context) error {
	return s.inTx(ctx, func(tx pgx.Tx, fx *effects) (err error) {
		fx.ready, err = queryReady(ctx, tx, `
			WITH due AS MATERIALIZED (
				SELECT job_seq, idx FROM job_items
				WHERE state = 'QUEUED' AND next_attempt_at <= now()
				ORDER BY job_seq, idx FOR UPDATE SKIP LOCKED),
			promoted AS (
				UPDATE job_items i SET next_attempt_at = NULL FROM due
				WHERE i.job_seq = due.job_seq AND i.idx = due.idx
				RETURNING i.model, i.job_seq)
			SELECT p.model, p.job_seq, j.created_at, count(*)
			FROM promoted p JOIN jobs j ON j.seq = p.job_seq GROUP BY 1, 2, 3`)
		return err
	})
}
