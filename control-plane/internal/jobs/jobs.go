package jobs

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

const jobColumns = `id, client_id, model, state, total, completed, failed, created_at, started_at, finished_at`

// scanJob reads jobColumns, followed by any extra columns.
func scanJob(row pgx.Row, extra ...any) (j core.Job, err error) {
	err = row.Scan(append([]any{&j.ID, &j.ClientID, &j.Model, &j.State, &j.Total, &j.Completed, &j.Failed,
		&j.CreatedAt, &j.StartedAt, &j.FinishedAt}, extra...)...)
	return j, err
}

// findJob looks a job up within one client.
func findJob(row pgx.Row, extra ...any) (core.Job, error) {
	j, err := scanJob(row, extra...)
	var pgErr *pgconn.PgError
	// 22021: the id holds bytes that are not valid text, so it cannot exist.
	if errors.Is(err, pgx.ErrNoRows) || errors.As(err, &pgErr) && pgErr.Code == "22021" {
		return core.Job{}, core.ErrNotFound
	}
	return j, err
}

func requestHash(j core.NewJob) []byte {
	h := sha256.New()
	for _, s := range append([]string{j.Model}, j.Inputs...) {
		h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(s))))
		h.Write([]byte(s))
	}
	return h.Sum(nil)
}

func (s *Store) Create(ctx context.Context, n core.NewJob) (job core.Job, created bool, err error) {
	if len(n.EstTokens) != len(n.Inputs) {
		return job, false, fmt.Errorf("%d token estimates for %d inputs", len(n.EstTokens), len(n.Inputs))
	}
	hash := requestHash(n)
	var key []byte
	if n.IdempotencyKey != "" {
		key = []byte(n.IdempotencyKey)
	}
	select {
	case s.creating <- struct{}{}:
		defer func() { <-s.creating }()
	case <-ctx.Done():
		return job, false, ctx.Err()
	}
	err = s.inTx(ctx, func(tx pgx.Tx, fx *effects) error {
		// One submission per client at a time: this is what makes the
		// idempotency lookup and the quota check free of races.
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock(hashtextextended($1, 0))`, n.ClientID); err != nil {
			return err
		}
		created = false
		if key != nil {
			var oldHash []byte
			job, err = scanJob(tx.QueryRow(ctx, `SELECT `+jobColumns+`, request_hash FROM jobs
				WHERE client_id = $1 AND idempotency_key = $2`, n.ClientID, key), &oldHash)
			if err == nil && string(oldHash) != string(hash) {
				return core.ErrIdempotencyUsed
			}
			if !errors.Is(err, pgx.ErrNoRows) {
				return err
			}
		}
		if n.MaxActiveItems > 0 {
			var active int
			if err := tx.QueryRow(ctx, `SELECT coalesce(sum(total - completed - failed), 0) FROM jobs
				WHERE client_id = $1 AND finished_at IS NULL`, n.ClientID).Scan(&active); err != nil {
				return err
			}
			if active+len(n.Inputs) > n.MaxActiveItems {
				return core.ErrQuotaExceeded
			}
		}
		var seq int64
		job, err = scanJob(tx.QueryRow(ctx, `
			INSERT INTO jobs (id, client_id, model, idempotency_key, request_hash, total)
			VALUES ($1, $2, $3, $4, $5, $6) RETURNING `+jobColumns+`, seq`,
			"job_"+rand.Text(), n.ClientID, n.Model, key, hash, len(n.Inputs)), &seq)
		if err != nil {
			return err
		}
		_, err := tx.CopyFrom(ctx, pgx.Identifier{"job_items"},
			[]string{"job_seq", "idx", "model", "input", "est_tokens"},
			pgx.CopyFromSlice(len(n.Inputs), func(i int) ([]any, error) {
				return []any{seq, i, n.Model, []byte(n.Inputs[i]), n.EstTokens[i]}, nil
			}))
		created = true
		fx.ready = append(fx.ready, ready{n.Model, seq, job.CreatedAt, len(n.Inputs)})
		return err
	})
	if err != nil {
		return core.Job{}, false, err
	}
	return job, created, nil
}

func (s *Store) Get(ctx context.Context, clientID, jobID string) (core.Job, error) {
	return findJob(s.pool.QueryRow(ctx,
		`SELECT `+jobColumns+` FROM jobs WHERE id = $1 AND client_id = $2`, jobID, clientID))
}

func (s *Store) Results(ctx context.Context, clientID, jobID string, after, limit int) ([]core.StoredResult, error) {
	var seq int64
	if _, err := findJob(s.pool.QueryRow(ctx,
		`SELECT `+jobColumns+`, seq FROM jobs WHERE id = $1 AND client_id = $2`, jobID, clientID), &seq); err != nil {
		return nil, err
	}
	rows, err := s.pool.Query(ctx, `
		SELECT i.idx, i.state, i.attempts, r.model_revision, r.vector, r.label, r.score, r.error
		FROM job_items i LEFT JOIN results r USING (job_seq, idx)
		WHERE i.job_seq = $1 AND i.idx > $2 ORDER BY i.idx LIMIT $3`, seq, after, limit)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (core.StoredResult, error) {
		var (
			r               core.StoredResult
			revision, label *string
			score           *float32
			vector, failure []byte
		)
		if err := row.Scan(&r.Index, &r.State, &r.Attempts, &revision, &vector, &label, &score, &failure); err != nil {
			return r, err
		}
		if revision == nil {
			return r, nil
		}
		r.ModelRevision = *revision
		r.Result = &core.ItemResult{ItemID: itemID(seq, r.Index)}
		switch {
		case failure != nil:
			return r, json.Unmarshal(failure, &r.Result.Err)
		case label != nil:
			r.Result.Label, r.Result.Score = *label, *score
		default:
			r.Result.Vector = make([]float32, len(vector)/4)
			_, err := binary.Decode(vector, binary.LittleEndian, r.Result.Vector)
			return r, err
		}
		return r, nil
	})
}

func (s *Store) Cancel(ctx context.Context, clientID, jobID string) (job core.Job, err error) {
	err = s.inTx(ctx, func(tx pgx.Tx, fx *effects) error {
		var seq int64
		if job, err = findJob(tx.QueryRow(ctx,
			`SELECT `+jobColumns+`, seq FROM jobs WHERE id = $1 AND client_id = $2`, jobID, clientID), &seq); err != nil {
			return err
		}
		// Two statements, because joining the update to the locked rows goes
		// quadratic when the job is newer than the table's statistics.
		var cancelled, claimable int
		if err := tx.QueryRow(ctx, `
			SELECT count(*), count(*) FILTER (WHERE claimable) FROM (
				SELECT state = 'QUEUED' AND next_attempt_at IS NULL AS claimable FROM job_items
				WHERE job_seq = $1 AND state IN ('QUEUED', 'RUNNING')
				ORDER BY idx FOR UPDATE)`, seq).Scan(&cancelled, &claimable); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `UPDATE job_items SET state = 'CANCELLED'
			WHERE job_seq = $1 AND state IN ('QUEUED', 'RUNNING')`, seq); err != nil {
			return err
		}
		if cancelled == 0 {
			// Whoever finished the last item also closed the job.
			job, err = findJob(tx.QueryRow(ctx, `SELECT `+jobColumns+` FROM jobs WHERE seq = $1`, seq))
			if err == nil && job.State != core.JobCancelled {
				return core.ErrJobFinished
			}
			return err
		}
		job, err = scanJob(tx.QueryRow(ctx, `
			UPDATE jobs SET state = 'CANCELLED', cancelled = $2, finished_at = now()
			WHERE seq = $1 RETURNING `+jobColumns, seq, cancelled))
		fx.ready = append(fx.ready, ready{job.Model, seq, job.CreatedAt, -claimable})
		fx.after = append(fx.after, s.metrics.JobsFinished.WithLabelValues(string(core.JobCancelled)).Inc)
		return err
	})
	if err != nil {
		return core.Job{}, err
	}
	return job, nil
}
