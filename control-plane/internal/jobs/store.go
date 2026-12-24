// Package jobs is the durable store for background work: jobs, their items,
// leases, retries and results, kept in PostgreSQL.
//
// Lock order: item rows by (job_seq, idx), then job rows by seq. Claims skip
// locked items instead of waiting for them.
package jobs

import (
	"context"
	"embed"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgconn"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
)

const (
	migrationLock     = 0x72656c6179 // "relay"
	maxTxTries        = 6
	reconcileInterval = 10 * time.Second
	maintenanceLimit  = 30 * time.Second
)

//go:embed migrations/*.sql
var migrations embed.FS

// Store implements core.JobStore and core.BackgroundStore.
type Store struct {
	pool    *pgxpool.Pool
	leases  config.Leases
	metrics *metrics.Metrics
	log     *slog.Logger

	backlog *backlog
	// commits is held shared from a commit until its effect on the backlog is
	// applied, and exclusively while reconcile takes its snapshot.
	commits sync.RWMutex
	// dirty asks for a reconcile: a commit failed and may or may not have taken
	// effect, or the last reconcile did not finish.
	dirty atomic.Bool
	// due wakes Run when a retry's backoff has passed.
	due chan struct{}
	// claiming serialises claims per model, so that they do not pick the same items.
	claiming sync.Map // model -> *sync.Mutex
	// creating keeps slow submissions from taking every connection.
	creating chan struct{}
}

var (
	_ core.JobStore        = (*Store)(nil)
	_ core.BackgroundStore = (*Store)(nil)
)

// Open connects, migrates the schema and recovers the state left by the previous process.
func Open(ctx context.Context, databaseURL string, cfg config.Config, m *metrics.Metrics, log *slog.Logger) (*Store, error) {
	pool, err := pgxpool.New(ctx, databaseURL)
	if err != nil {
		return nil, err
	}
	s := &Store{
		pool: pool, leases: cfg.Leases, metrics: m, log: log,
		backlog: newBacklog(), due: make(chan struct{}, 1),
		creating: make(chan struct{}, max(1, pool.Config().MaxConns/2)),
	}
	for _, step := range []struct {
		name string
		run  func(context.Context) error
	}{{"migrate", s.migrate}, {"extend leases", s.extendLeases}, {"load backlog", s.reconcile}} {
		if err := step.run(ctx); err != nil {
			pool.Close()
			return nil, fmt.Errorf("%s: %w", step.name, err)
		}
	}
	return s, nil
}

func (s *Store) Ping(ctx context.Context) error { return s.pool.Ping(ctx) }

func (s *Store) Close() { s.pool.Close() }

func (s *Store) migrate(ctx context.Context) error {
	files, err := migrations.ReadDir("migrations")
	if err != nil {
		return err
	}
	return pgx.BeginFunc(ctx, s.pool, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, `SELECT pg_advisory_xact_lock($1)`, migrationLock); err != nil {
			return err
		}
		if _, err := tx.Exec(ctx, `CREATE TABLE IF NOT EXISTS schema_version (version int PRIMARY KEY)`); err != nil {
			return err
		}
		var version int
		if err := tx.QueryRow(ctx, `SELECT coalesce(max(version), 0) FROM schema_version`).Scan(&version); err != nil {
			return err
		}
		for i := version; i < len(files); i++ {
			sql, err := migrations.ReadFile("migrations/" + files[i].Name())
			if err != nil {
				return err
			}
			if _, err := tx.Exec(ctx, string(sql)); err != nil {
				return fmt.Errorf("%s: %w", files[i].Name(), err)
			}
			if _, err := tx.Exec(ctx, `INSERT INTO schema_version VALUES ($1)`, i+1); err != nil {
				return err
			}
		}
		return nil
	})
}

// extendLeases gives running batches a full lease from now. Nobody could renew
// them while the control plane was down, so an expired lease says nothing yet.
func (s *Store) extendLeases(ctx context.Context) error {
	return s.inTx(ctx, func(tx pgx.Tx, _ *effects) error {
		_, err := tx.Exec(ctx, `
			WITH leased AS MATERIALIZED (
				SELECT job_seq, idx FROM job_items WHERE state = 'RUNNING'
				ORDER BY job_seq, idx FOR UPDATE)
			UPDATE job_items i SET lease_until = greatest(i.lease_until, now() + $1::interval)
			FROM leased l WHERE i.job_seq = l.job_seq AND i.idx = l.idx`, config.MS(s.leases.LeaseMS))
		return err
	})
}

// Run reaps expired leases, makes due retries claimable and checks the backlog
// against the database until ctx ends.
func (s *Store) Run(ctx context.Context) {
	tick := time.NewTicker(config.MS(s.leases.ReapIntervalMS))
	defer tick.Stop()
	reconciled := time.Now()
	for {
		steps := []func(context.Context) error{s.promote}
		select {
		case <-ctx.Done():
			return
		case <-s.due:
		case <-tick.C:
			steps = append(steps, s.reap)
			if s.dirty.Load() || time.Since(reconciled) >= reconcileInterval {
				steps = append(steps, s.reconcile)
				reconciled = time.Now()
			}
		}
		for _, step := range steps {
			stepCtx, cancel := context.WithTimeout(ctx, maintenanceLimit)
			err := step(stepCtx)
			cancel()
			if err != nil && ctx.Err() == nil {
				s.log.Error("job store maintenance failed", "error", err)
			}
		}
	}
}

// effects collects what must happen in memory once a transaction has committed.
type effects struct {
	ready []ready
	after []func()
}

// inTx runs fn in a transaction, repeating it on deadlocks and serialization
// failures. fn must start from scratch each time.
func (s *Store) inTx(ctx context.Context, fn func(pgx.Tx, *effects) error) error {
	for try := 1; ; try++ {
		err := s.tryTx(ctx, fn)
		var pgErr *pgconn.PgError
		if try == maxTxTries || !errors.As(err, &pgErr) || (pgErr.Code != "40P01" && pgErr.Code != "40001") {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(rand.N(10 * time.Millisecond << try)):
		}
	}
}

func (s *Store) tryTx(ctx context.Context, fn func(pgx.Tx, *effects) error) error {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return err
	}
	defer tx.Rollback(context.WithoutCancel(ctx))
	var fx effects
	if err := fn(tx, &fx); err != nil {
		return err
	}
	if err := s.commit(ctx, tx, fx.ready); err != nil {
		return err
	}
	for _, f := range fx.after {
		f()
	}
	return nil
}

func (s *Store) commit(ctx context.Context, tx pgx.Tx, changes []ready) error {
	s.commits.RLock()
	defer s.commits.RUnlock()
	if err := tx.Commit(ctx); err != nil {
		s.dirty.Store(true)
		return err
	}
	s.backlog.apply(changes)
	return nil
}

// reconcile replaces the in-memory backlog with what the database holds.
//
// The snapshot is taken while no commit is between the database and memory;
// changes applied after it are journalled and added to the counts read from it.
// The result is therefore exact even though claims go on during the count.
func (s *Store) reconcile(ctx context.Context) error {
	tx, err := s.pool.BeginTx(ctx, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly})
	if err != nil {
		return err
	}
	defer tx.Rollback(context.WithoutCancel(ctx))

	s.commits.Lock()
	s.dirty.Store(false)
	_, err = tx.Exec(ctx, `SELECT pg_current_snapshot()`)
	s.backlog.startJournal()
	s.commits.Unlock()

	var counts []ready
	if err == nil {
		counts, err = queryReady(ctx, tx, `
			SELECT i.model, i.job_seq, j.created_at, i.n
			FROM (SELECT model, job_seq, count(*) AS n FROM job_items
			      WHERE state = 'QUEUED' AND next_attempt_at IS NULL
			      GROUP BY model, job_seq) i
			JOIN jobs j ON j.seq = i.job_seq`)
	}
	if err != nil {
		s.dirty.Store(true) // try again at the next tick
		return err
	}
	s.backlog.replace(counts)
	return nil
}

func queryReady(ctx context.Context, tx pgx.Tx, sql string) ([]ready, error) {
	rows, err := tx.Query(ctx, sql)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(r pgx.CollectableRow) (c ready, err error) {
		return c, r.Scan(&c.model, &c.job, &c.arrived, &c.n)
	})
}
