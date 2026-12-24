package api

import (
	"context"
	"net/http"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"

	"github.com/aaditya0602/relay/control-plane/internal/core"
)

const (
	// Recorded when the client hangs up; nothing is sent.
	statusClientGone = 499

	defaultPageSize = 100
	maxPageSize     = 1000
	maxKeyLength    = 255
)

// EstimateTokens guesses the token count without a tokenizer: about four bytes
// per token, rounded up, plus the two special tokens, capped at maxTokens.
func EstimateTokens(input string, maxTokens int) int {
	return min((len(input)+3)/4+2, maxTokens)
}

// checkModel and checkInput write the error response when they return false.
func (s *server) checkModel(w http.ResponseWriter, r *http.Request, model string) bool {
	if model == "" {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "model is required")
		return false
	}
	if _, ok := s.cfg.Models[model]; !ok {
		writeError(w, r, http.StatusNotFound, "unknown_model", "model is not configured")
		return false
	}
	return true
}

func (s *server) checkInput(w http.ResponseWriter, r *http.Request, input string) bool {
	switch {
	case len(input) > s.cfg.Limits.MaxInputBytes:
		writeError(w, r, http.StatusRequestEntityTooLarge, "too_large", "input is too large")
	case strings.TrimSpace(input) == "":
		writeError(w, r, http.StatusBadRequest, "invalid_request", "input must not be empty")
	case strings.IndexByte(input, 0) >= 0:
		writeError(w, r, http.StatusBadRequest, "invalid_request", "input must not contain NUL")
	default:
		return true
	}
	return false
}

type classification struct {
	Label string  `json:"label"`
	Score float32 `json:"score"`
}

type inferenceResponse struct {
	RequestID     string    `json:"request_id"`
	Model         string    `json:"model"`
	ModelRevision string    `json:"model_revision"`
	Embedding     []float32 `json:"embedding,omitempty"`
	*classification
	LatencyMS float64 `json:"latency_ms"`
	QueueMS   float64 `json:"queue_ms"`
	BatchSize int     `json:"batch_size"`
}

func (s *server) inference(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	propagator := propagation.TraceContext{}
	ctx := propagator.Extract(r.Context(), propagation.HeaderCarrier(r.Header))
	ctx, span := otel.Tracer("relay/api").Start(ctx, "POST /v1/inference", trace.WithSpanKind(trace.SpanKindServer))
	defer func() {
		if rec, ok := w.(*recorder); ok {
			span.SetAttributes(attribute.Int("http.response.status_code", rec.status))
			if rec.status >= 500 {
				span.SetStatus(codes.Error, http.StatusText(rec.status))
			}
		}
		span.End()
	}()

	var req struct {
		Model     string `json:"model"`
		Input     string `json:"input"`
		TimeoutMS *int   `json:"timeout_ms"`
	}
	if !decode(w, r, s.cfg.Limits.MaxBodyBytes, &req) || !s.checkModel(w, r, req.Model) || !s.checkInput(w, r, req.Input) {
		return
	}
	timeout := s.cfg.Limits.DefaultTimeoutMS
	if req.TimeoutMS != nil {
		timeout = *req.TimeoutMS
		if timeout < 1 || timeout > s.cfg.Limits.MaxTimeoutMS {
			writeError(w, r, http.StatusBadRequest, "invalid_request",
				"timeout_ms must be between 1 and "+strconv.Itoa(s.cfg.Limits.MaxTimeoutMS))
			return
		}
	}
	span.SetAttributes(attribute.String("relay.model", req.Model))
	observe := func(outcome string) {
		s.m.InferenceLatency.WithLabelValues(req.Model, outcome).Observe(time.Since(start).Seconds())
	}

	carrier := propagation.MapCarrier{}
	propagator.Inject(ctx, carrier)
	item := core.Item{
		ID:          requestID(r),
		ClientID:    clientOf(r).id,
		Model:       req.Model,
		Class:       core.Interactive,
		Input:       req.Input,
		EstTokens:   EstimateTokens(req.Input, s.cfg.Models[req.Model].MaxTokens),
		Arrived:     start,
		Deadline:    start.Add(time.Duration(timeout) * time.Millisecond),
		TraceParent: carrier["traceparent"],
	}
	wait, cancel := context.WithDeadline(ctx, item.Deadline)
	defer cancel()
	done, err := s.sched.Submit(item)
	if err != nil {
		observe("rejected")
		s.writeErr(w, r, err)
		return
	}

	var o core.Outcome
	select {
	case o = <-done:
	case <-wait.Done():
		s.sched.Abandon(item.ID)
		if r.Context().Err() != nil {
			observe("error")
			w.WriteHeader(statusClientGone)
			return
		}
		observe("timeout")
		s.writeErr(w, r, core.ErrDeadline)
		return
	}

	switch {
	case o.Err != nil:
		switch o.Err {
		case core.ErrDeadline:
			observe("timeout")
		case core.ErrShuttingDown:
			observe("rejected")
		default:
			observe("error")
		}
		s.writeErr(w, r, o.Err)
	case o.Result.Err != nil && o.Result.Err.Retryable:
		observe("error")
		writeError(w, r, http.StatusBadGateway, "worker_failed", o.Result.Err.Message)
	case o.Result.Err != nil:
		observe("error")
		writeError(w, r, http.StatusUnprocessableEntity, "inference_failed", o.Result.Err.Message)
	default:
		res := inferenceResponse{
			RequestID: item.ID, Model: req.Model, ModelRevision: o.ModelRevision,
			Embedding: o.Result.Vector,
			LatencyMS: ms(time.Since(start)), QueueMS: ms(o.QueueTime), BatchSize: o.BatchSize,
		}
		if o.Result.Vector == nil {
			res.classification = &classification{o.Result.Label, o.Result.Score}
		}
		observe("ok")
		_ = writeJSON(w, http.StatusOK, res)
	}
}

type jobResponse struct {
	JobID      string        `json:"job_id"`
	Model      string        `json:"model"`
	State      core.JobState `json:"state"`
	Total      int           `json:"total"`
	Completed  int           `json:"completed"`
	Failed     int           `json:"failed"`
	Pending    int           `json:"pending"`
	CreatedAt  time.Time     `json:"created_at"`
	StartedAt  *time.Time    `json:"started_at"`
	FinishedAt *time.Time    `json:"finished_at"`
}

func jobJSON(j core.Job) jobResponse {
	pending := 0
	if j.State == core.JobQueued || j.State == core.JobRunning {
		pending = j.Total - j.Completed - j.Failed
	}
	return jobResponse{j.ID, j.Model, j.State, j.Total, j.Completed, j.Failed, pending,
		j.CreatedAt, j.StartedAt, j.FinishedAt}
}

func (s *server) createJob(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Model  string   `json:"model"`
		Inputs []string `json:"inputs"`
	}
	select {
	case s.jobBodies <- struct{}{}:
		defer func() { <-s.jobBodies }()
	case <-r.Context().Done():
		w.WriteHeader(statusClientGone)
		return
	}
	if !decode(w, r, s.cfg.Limits.MaxJobBodyBytes, &req) || !s.checkModel(w, r, req.Model) {
		return
	}
	if len(req.Inputs) == 0 {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "inputs must not be empty")
		return
	}
	if len(req.Inputs) > s.cfg.Limits.MaxJobItems {
		writeError(w, r, http.StatusRequestEntityTooLarge, "too_large", "too many inputs")
		return
	}
	key := r.Header.Get("Idempotency-Key")
	if len(key) > maxKeyLength || !utf8.ValidString(key) {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "bad Idempotency-Key")
		return
	}
	maxTokens := s.cfg.Models[req.Model].MaxTokens
	tokens := make([]int, len(req.Inputs))
	for i, in := range req.Inputs {
		if !s.checkInput(w, r, in) {
			return
		}
		tokens[i] = EstimateTokens(in, maxTokens)
	}
	c := clientOf(r)
	job, created, err := s.jobs.Create(r.Context(), core.NewJob{
		ClientID: c.id, Model: req.Model, Inputs: req.Inputs, EstTokens: tokens,
		IdempotencyKey: key, MaxActiveItems: c.quota.MaxActiveItems,
	})
	if err != nil {
		s.writeErr(w, r, err)
		return
	}
	status := http.StatusOK
	if created {
		status = http.StatusAccepted
	}
	_ = writeJSON(w, status, jobJSON(job))
}

// jobID rejects ids the database could not even compare against.
func (s *server) jobID(w http.ResponseWriter, r *http.Request) (string, bool) {
	id := r.PathValue("job_id")
	if !utf8.ValidString(id) || strings.IndexByte(id, 0) >= 0 {
		s.writeErr(w, r, core.ErrNotFound)
		return "", false
	}
	return id, true
}

func (s *server) getJob(w http.ResponseWriter, r *http.Request) {
	s.jobCall(w, r, s.jobs.Get)
}

func (s *server) cancelJob(w http.ResponseWriter, r *http.Request) {
	s.jobCall(w, r, s.jobs.Cancel)
}

func (s *server) jobCall(w http.ResponseWriter, r *http.Request,
	call func(ctx context.Context, clientID, jobID string) (core.Job, error)) {
	id, ok := s.jobID(w, r)
	if !ok {
		return
	}
	job, err := call(r.Context(), clientOf(r).id, id)
	if err != nil {
		s.writeErr(w, r, err)
		return
	}
	_ = writeJSON(w, http.StatusOK, jobJSON(job))
}

type itemError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type resultItem struct {
	Index         int       `json:"index"`
	State         string    `json:"state"`
	Attempts      int       `json:"attempts"`
	ModelRevision string    `json:"model_revision,omitempty"`
	Embedding     []float32 `json:"embedding,omitempty"`
	*classification
	Error *itemError `json:"error,omitempty"`
}

// queryInt returns def when the parameter is absent.
func queryInt(r *http.Request, name string, def, lo, hi int) (int, bool) {
	v := r.URL.Query().Get(name)
	if v == "" {
		return def, true
	}
	n, err := strconv.Atoi(v)
	return n, err == nil && n >= lo && n <= hi
}

func (s *server) jobResults(w http.ResponseWriter, r *http.Request) {
	id, ok := s.jobID(w, r)
	if !ok {
		return
	}
	after, okAfter := queryInt(r, "after", -1, -1, 1<<31-1)
	limit, okLimit := queryInt(r, "limit", defaultPageSize, 1, maxPageSize)
	if !okAfter || !okLimit {
		writeError(w, r, http.StatusBadRequest, "invalid_request", "after must be at least -1 and limit between 1 and 1000")
		return
	}
	client := clientOf(r).id
	// The state is read first so a finished state never accompanies older results.
	job, err := s.jobs.Get(r.Context(), client, id)
	if err != nil {
		s.writeErr(w, r, err)
		return
	}
	results, err := s.jobs.Results(r.Context(), client, id, after, limit)
	if err != nil {
		s.writeErr(w, r, err)
		return
	}
	items := make([]resultItem, len(results))
	for i, sr := range results {
		it := resultItem{Index: sr.Index, State: sr.State, Attempts: sr.Attempts, ModelRevision: sr.ModelRevision}
		if res := sr.Result; res != nil {
			switch {
			case res.Err != nil:
				it.Error = &itemError{res.Err.Code, res.Err.Message}
			case res.Vector != nil:
				it.Embedding = res.Vector
			default:
				it.classification = &classification{res.Label, res.Score}
			}
		}
		items[i] = it
	}
	var next *int
	if n := len(items); n > 0 && items[n-1].Index < job.Total-1 {
		next = &items[n-1].Index
	}
	_ = writeJSON(w, http.StatusOK, struct {
		JobID     string        `json:"job_id"`
		State     core.JobState `json:"state"`
		NextAfter *int          `json:"next_after"`
		Items     []resultItem  `json:"items"`
	}{job.ID, job.State, next, items})
}
