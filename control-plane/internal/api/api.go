// Package api serves the client and worker HTTP protocol.
package api

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"runtime/debug"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"golang.org/x/time/rate"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
	"github.com/aaditya0602/relay/control-plane/internal/registry"
)

// Worker bodies carry whole batches of vectors, so the client limit does not fit them.
const maxWorkerBody = 32 << 20

// A job body is held in memory while it is decoded and stored, so only this
// many are processed at once; the others wait.
const maxConcurrentJobBodies = 2

type client struct {
	id      string
	keyHash [sha256.Size]byte
	quota   config.Quota
	limiter *rate.Limiter // nil when unlimited
}

type server struct {
	cfg        config.Config
	sched      core.Scheduler
	jobs       core.JobStore
	reg        *registry.Registry
	m          *metrics.Metrics
	ready      func(context.Context) error
	log        *slog.Logger
	clients    []client
	workerHash [sha256.Size]byte
	mux        *http.ServeMux
	jobBodies  chan struct{}

	draining   atomic.Bool
	inflight   atomic.Int64 // client submissions still being served
	claimCtx   context.Context
	stopClaims context.CancelFunc
}

// New returns the handler. It also has a Drain(context.Context) method for shutdown.
func New(cfg config.Config, sched core.Scheduler, jobs core.JobStore, reg *registry.Registry,
	m *metrics.Metrics, gatherer prometheus.Gatherer, ready func(context.Context) error, log *slog.Logger) http.Handler {
	s := &server{
		cfg: cfg, sched: sched, jobs: jobs, reg: reg, m: m, ready: ready, log: log,
		workerHash: sha256.Sum256([]byte(cfg.WorkerToken)),
		mux:        http.NewServeMux(),
		jobBodies:  make(chan struct{}, maxConcurrentJobBodies),
	}
	s.claimCtx, s.stopClaims = context.WithCancel(context.Background())
	for id, key := range cfg.APIKeys {
		c := client{id: id, keyHash: sha256.Sum256([]byte(key)), quota: cfg.QuotaFor(id)}
		if q := c.quota; q.RatePerSecond > 0 {
			c.limiter = rate.NewLimiter(rate.Limit(q.RatePerSecond), max(q.Burst, 1))
		}
		s.clients = append(s.clients, c)
	}

	s.mux.HandleFunc("POST /v1/inference", s.clientAuth(s.submission(s.inference)))
	s.mux.HandleFunc("POST /v1/jobs", s.clientAuth(s.submission(s.createJob)))
	s.mux.HandleFunc("GET /v1/jobs/{job_id}", s.clientAuth(s.getJob))
	s.mux.HandleFunc("GET /v1/jobs/{job_id}/results", s.clientAuth(s.jobResults))
	s.mux.HandleFunc("POST /v1/jobs/{job_id}/cancel", s.clientAuth(s.cancelJob))

	s.mux.HandleFunc("POST /internal/workers/register", s.workerAuth(s.register))
	s.mux.HandleFunc("POST /internal/workers/heartbeat", s.workerAuth(s.heartbeat))
	s.mux.HandleFunc("POST /internal/workers/claim", s.workerAuth(s.claim))
	s.mux.HandleFunc("POST /internal/workers/complete", s.workerAuth(s.complete))
	s.mux.HandleFunc("POST /internal/workers/fail", s.workerAuth(s.fail))

	s.mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	s.mux.HandleFunc("GET /readyz", s.readyz)
	s.mux.Handle("GET /metrics", promhttp.HandlerFor(gatherer, promhttp.HandlerOpts{}))
	s.mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, r, http.StatusNotFound, "not_found", "no such endpoint")
	})
	return s
}

// Drain fails readiness and refuses new submissions, waits for the ones in
// flight, then ends worker long polls. The listener must stay open meanwhile,
// or workers could not deliver the results being waited for.
func (s *server) Drain(ctx context.Context) {
	s.draining.Store(true)
	defer s.stopClaims()
	t := time.NewTicker(10 * time.Millisecond)
	defer t.Stop()
	for s.inflight.Load() > 0 {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

type ctxKey int

const (
	requestKey ctxKey = iota
	clientKey
)

type requestInfo struct{ id, client string }

func requestID(r *http.Request) string {
	if i, ok := r.Context().Value(requestKey).(*requestInfo); ok {
		return i.id
	}
	return ""
}

type recorder struct {
	http.ResponseWriter
	status int
}

func (w *recorder) WriteHeader(status int) {
	if w.status == 0 {
		w.status = status
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *recorder) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	return w.ResponseWriter.Write(b)
}

func (w *recorder) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// ServeHTTP assigns the request id, recovers panics, and records one log line
// and one counter increment per request.
func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	info := &requestInfo{id: "req_" + strings.ToLower(rand.Text())}
	r = r.WithContext(context.WithValue(r.Context(), requestKey, info))
	rec := &recorder{ResponseWriter: w}
	rec.Header().Set("X-Request-ID", info.id)
	defer func() {
		if v := recover(); v != nil {
			if v == http.ErrAbortHandler {
				panic(v)
			}
			s.log.Error("panic", "request_id", info.id, "panic", fmt.Sprint(v), "stack", string(debug.Stack()))
			if rec.status == 0 {
				writeError(rec, r, http.StatusInternalServerError, "internal", "internal error")
			}
		}
		// The pattern, never the raw path, keeps metric cardinality bounded.
		route := r.Pattern
		if route == "" || route == "/" {
			route = "unmatched"
		}
		if rec.status == 0 {
			rec.status = http.StatusOK
		}
		s.m.HTTPRequests.WithLabelValues(route, strconv.Itoa(rec.status)).Inc()
		s.log.Info("request", "request_id", info.id, "method", r.Method, "route", route, "status", rec.status,
			"client", info.client, "duration_ms", ms(time.Since(start)))
	}()
	s.mux.ServeHTTP(rec, r)
}

// bearerHash hashes the presented token so comparisons take constant time
// whatever its length.
func bearerHash(r *http.Request) ([sha256.Size]byte, bool) {
	scheme, token, ok := strings.Cut(r.Header.Get("Authorization"), " ")
	return sha256.Sum256([]byte(token)), ok && strings.EqualFold(scheme, "Bearer") && token != ""
}

func (s *server) clientAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		h, ok := bearerHash(r)
		var found *client
		for i := range s.clients {
			if subtle.ConstantTimeCompare(h[:], s.clients[i].keyHash[:]) == 1 {
				found = &s.clients[i]
			}
		}
		if !ok || found == nil {
			writeError(w, r, http.StatusUnauthorized, "unauthorized", "missing or wrong API key")
			return
		}
		if i, ok := r.Context().Value(requestKey).(*requestInfo); ok {
			i.client = found.id
		}
		next(w, r.WithContext(context.WithValue(r.Context(), clientKey, found)))
	}
}

func (s *server) workerAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		h, ok := bearerHash(r)
		if !ok || s.cfg.WorkerToken == "" || subtle.ConstantTimeCompare(h[:], s.workerHash[:]) != 1 {
			writeError(w, r, http.StatusUnauthorized, "unauthorized", "missing or wrong worker token")
			return
		}
		next(w, r)
	}
}

func clientOf(r *http.Request) *client { return r.Context().Value(clientKey).(*client) }

// submission applies draining and the client's rate limit to work-creating endpoints.
func (s *server) submission(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Count before checking, so Drain cannot miss a request that got through.
		s.inflight.Add(1)
		defer s.inflight.Add(-1)
		if s.draining.Load() {
			s.writeErr(w, r, core.ErrShuttingDown)
			return
		}
		if l := clientOf(r).limiter; l != nil {
			res := l.Reserve()
			if d := res.Delay(); d > 0 {
				res.Cancel()
				w.Header().Set("Retry-After", strconv.Itoa(int((d+time.Second-1)/time.Second)))
				writeError(w, r, http.StatusTooManyRequests, "rate_limited", "request rate limit exceeded")
				return
			}
		}
		next(w, r)
	}
}

func (s *server) readyz(w http.ResponseWriter, r *http.Request) {
	if s.draining.Load() {
		s.writeErr(w, r, core.ErrShuttingDown)
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	if err := s.ready(ctx); err != nil {
		s.log.Warn("not ready", "error", err)
		w.Header().Set("Retry-After", "1")
		writeError(w, r, http.StatusServiceUnavailable, "not_ready", "dependencies unavailable")
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

// decode reads one JSON value of at most limit bytes into v, writing the error
// response itself when it returns false.
func decode(w http.ResponseWriter, r *http.Request, limit int64, v any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, limit))
	if err != nil {
		if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
			writeError(w, r, http.StatusRequestEntityTooLarge, "too_large", "request body is too large")
		} else {
			writeError(w, r, http.StatusBadRequest, "invalid_request", "could not read the request body")
		}
		return false
	}
	// encoding/json silently replaces invalid UTF-8, so check the raw bytes.
	if !utf8.Valid(body) {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "body is not valid UTF-8")
		return false
	}
	d := json.NewDecoder(bytes.NewReader(body))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "invalid JSON: "+err.Error())
		return false
	}
	if _, err := d.Token(); err != io.EOF {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "unexpected data after the JSON body")
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, status int, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		status, b = http.StatusInternalServerError, []byte(`{"error":{"code":"internal","message":"internal error"}}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if _, werr := w.Write(b); werr != nil {
		return werr
	}
	return err
}

func writeError(w http.ResponseWriter, r *http.Request, status int, code, message string) {
	type body struct {
		Code      string `json:"code"`
		Message   string `json:"message"`
		RequestID string `json:"request_id"`
	}
	_ = writeJSON(w, status, map[string]body{"error": {code, message, requestID(r)}})
}

var errorStatus = []struct {
	err    error
	status int
	code   string
}{
	{core.ErrQueueFull, http.StatusServiceUnavailable, "queue_full"},
	{core.ErrShuttingDown, http.StatusServiceUnavailable, "shutting_down"},
	{core.ErrQuotaExceeded, http.StatusTooManyRequests, "quota_exceeded"},
	{core.ErrDeadline, http.StatusGatewayTimeout, "deadline_exceeded"},
	{core.ErrUnknownWorker, http.StatusNotFound, "unknown_worker"},
	{core.ErrNotFound, http.StatusNotFound, "not_found"},
	{core.ErrJobFinished, http.StatusConflict, "job_finished"},
	{core.ErrIdempotencyUsed, http.StatusConflict, "idempotency_conflict"},
}

// writeErr maps a scheduler or store error to its response. Anything
// unrecognised is logged and hidden from the caller.
func (s *server) writeErr(w http.ResponseWriter, r *http.Request, err error) {
	for _, e := range errorStatus {
		if errors.Is(err, e.err) {
			if e.status == http.StatusServiceUnavailable || e.status == http.StatusTooManyRequests {
				w.Header().Set("Retry-After", "1")
			}
			writeError(w, r, e.status, e.code, e.err.Error())
			return
		}
	}
	s.log.Error("request failed", "request_id", requestID(r), "error", err)
	writeError(w, r, http.StatusInternalServerError, "internal", "internal error")
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
