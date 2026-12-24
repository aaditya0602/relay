package api

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"math"
	"net/http"
	"time"

	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/registry"
)

const maxClaimWait = 30 * time.Second

var empty = struct{}{}

func badRequest(w http.ResponseWriter, r *http.Request, message string) {
	writeError(w, r, http.StatusBadRequest, "invalid_request", message)
}

func (s *server) register(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkerID string           `json:"worker_id"`
		Device   string           `json:"device"`
		Runtime  string           `json:"runtime"`
		Models   []registry.Model `json:"models"`
	}
	if !decode(w, r, maxWorkerBody, &req) {
		return
	}
	if req.WorkerID == "" || len(req.Models) == 0 {
		badRequest(w, r, "worker_id and models are required")
		return
	}
	s.reg.Register(registry.Worker{ID: req.WorkerID, Device: req.Device, Runtime: req.Runtime, Models: req.Models})
	s.log.Info("worker registered", "worker_id", req.WorkerID, "device", req.Device, "runtime", req.Runtime)
	_ = writeJSON(w, http.StatusOK, map[string]int{
		"heartbeat_ms": s.cfg.Leases.HeartbeatMS, "lease_ms": s.cfg.Leases.LeaseMS,
	})
}

func (s *server) heartbeat(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkerID   string  `json:"worker_id"`
		Status     string  `json:"status"`
		BatchID    string  `json:"batch_id"`
		CPUPercent float64 `json:"cpu_percent"`
		RSSBytes   uint64  `json:"rss_bytes"`
	}
	if !decode(w, r, maxWorkerBody, &req) {
		return
	}
	switch req.Status {
	case registry.Available, registry.Running, registry.Draining, registry.Offline:
	default:
		badRequest(w, r, "status must be available, running, draining or offline")
		return
	}
	if err := s.reg.Heartbeat(req.WorkerID, req.Status, req.BatchID, req.CPUPercent, req.RSSBytes); err != nil {
		s.writeErr(w, r, err)
		return
	}
	switch {
	case req.Status == registry.Offline:
		// The worker is already gone from the registry, so finish even if it hangs up.
		s.sched.ReleaseWorker(context.WithoutCancel(r.Context()), req.WorkerID)
	case req.BatchID != "":
		// A batch that is unknown or reassigned is settled at completion, not here.
		if err := s.sched.Renew(r.Context(), req.WorkerID, req.BatchID); err != nil {
			s.log.Warn("lease not renewed", "worker_id", req.WorkerID, "batch_id", req.BatchID, "error", err)
		}
	}
	_ = writeJSON(w, http.StatusOK, empty)
}

type claimItem struct {
	ID    string `json:"id"`
	Input string `json:"input"`
}

func (s *server) claim(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkerID string `json:"worker_id"`
		WaitMS   int    `json:"wait_ms"`
	}
	if !decode(w, r, maxWorkerBody, &req) {
		return
	}
	if req.WaitMS < 0 {
		badRequest(w, r, "wait_ms must not be negative")
		return
	}
	models, ok := s.reg.Models(req.WorkerID)
	if !ok {
		s.writeErr(w, r, core.ErrUnknownWorker)
		return
	}
	// Clamp before converting so a huge value cannot overflow.
	wait := time.Duration(min(req.WaitMS, int(maxClaimWait/time.Millisecond))) * time.Millisecond
	ctx, cancel := context.WithTimeout(r.Context(), wait)
	defer cancel()
	defer context.AfterFunc(s.claimCtx, cancel)()

	b, err := s.sched.Claim(ctx, req.WorkerID, models)
	if err != nil && !(ctx.Err() != nil && errors.Is(err, ctx.Err())) {
		s.writeErr(w, r, err)
		return
	}
	if b == nil {
		w.WriteHeader(http.StatusNoContent)
		return
	}

	items := make([]claimItem, len(b.Items))
	for i, it := range b.Items {
		items[i] = claimItem{it.ID, it.Input}
	}
	err = r.Context().Err()
	if err == nil {
		err = writeJSON(w, http.StatusOK, struct {
			BatchID     string      `json:"batch_id"`
			Model       string      `json:"model"`
			Class       string      `json:"class"`
			LeaseMS     int         `json:"lease_ms"`
			TraceParent string      `json:"traceparent"`
			Items       []claimItem `json:"items"`
		}{b.ID, b.Model, b.Class.String(), s.cfg.Leases.LeaseMS, b.TraceParent, items})
	}
	if err == nil {
		// Small responses sit in a buffer; flushing surfaces a dead connection.
		if ferr := http.NewResponseController(w).Flush(); !errors.Is(ferr, http.ErrNotSupported) {
			err = ferr
		}
	}
	if err != nil {
		s.log.Warn("claim not delivered", "worker_id", req.WorkerID, "batch_id", b.ID, "error", err)
		cause := core.ItemError{Code: "claim_undelivered", Message: "the worker did not receive the batch", Retryable: true}
		if err := s.sched.Fail(context.WithoutCancel(r.Context()), req.WorkerID, b.ID, cause); err != nil {
			s.log.Error("releasing undelivered batch", "batch_id", b.ID, "error", err)
		}
	}
}

// decodeVector unpacks base64 little-endian float32 values.
func decodeVector(b64 string) ([]float32, error) {
	raw, err := base64.StdEncoding.DecodeString(b64)
	if err != nil || len(raw) == 0 || len(raw)%4 != 0 {
		return nil, errors.New("vector_b64 must be base64 of little-endian float32 values")
	}
	v := make([]float32, len(raw)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		if f := float64(v[i]); math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, errors.New("vector contains a non-finite value")
		}
	}
	return v, nil
}

func (s *server) complete(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkerID      string  `json:"worker_id"`
		BatchID       string  `json:"batch_id"`
		ModelRevision string  `json:"model_revision"`
		TokenizeMS    float64 `json:"tokenize_ms"`
		InferMS       float64 `json:"infer_ms"`
		TotalMS       float64 `json:"total_ms"`
		ActualTokens  int     `json:"actual_tokens"`
		PaddedTokens  int     `json:"padded_tokens"`
		Results       []struct {
			ID        string          `json:"id"`
			VectorB64 *string         `json:"vector_b64"`
			Label     string          `json:"label"`
			Score     float32         `json:"score"`
			Error     *core.ItemError `json:"error"`
		} `json:"results"`
	}
	if !decode(w, r, maxWorkerBody, &req) {
		return
	}
	// Negative values would panic the counters downstream.
	if req.WorkerID == "" || req.BatchID == "" || req.ActualTokens < 0 || req.PaddedTokens < 0 ||
		req.TokenizeMS < 0 || req.InferMS < 0 || req.TotalMS < 0 {
		badRequest(w, r, "worker_id and batch_id are required, timings and token counts must not be negative")
		return
	}
	report := core.BatchReport{
		WorkerID: req.WorkerID, BatchID: req.BatchID, ModelRevision: req.ModelRevision,
		TokenizeMS: req.TokenizeMS, InferMS: req.InferMS, TotalMS: req.TotalMS,
		ActualTokens: req.ActualTokens, PaddedTokens: req.PaddedTokens,
		Results: make([]core.ItemResult, len(req.Results)),
	}
	for i, in := range req.Results {
		set := 0
		for _, ok := range []bool{in.VectorB64 != nil, in.Label != "", in.Error != nil} {
			if ok {
				set++
			}
		}
		if in.ID == "" || set != 1 {
			badRequest(w, r, "each result needs an id and exactly one of vector_b64, label or error")
			return
		}
		out := core.ItemResult{ItemID: in.ID, Label: in.Label, Score: in.Score, Err: in.Error}
		if in.VectorB64 != nil {
			v, err := decodeVector(*in.VectorB64)
			if err != nil {
				badRequest(w, r, err.Error())
				return
			}
			out.Vector = v
		}
		report.Results[i] = out
	}
	accepted, stale, err := s.sched.Complete(r.Context(), report)
	if err != nil {
		s.writeErr(w, r, err)
		return
	}
	_ = writeJSON(w, http.StatusOK, map[string]int{"accepted": accepted, "stale": stale})
}

func (s *server) fail(w http.ResponseWriter, r *http.Request) {
	var req struct {
		WorkerID string         `json:"worker_id"`
		BatchID  string         `json:"batch_id"`
		Error    core.ItemError `json:"error"`
	}
	if !decode(w, r, maxWorkerBody, &req) {
		return
	}
	if req.WorkerID == "" || req.BatchID == "" || req.Error.Code == "" {
		badRequest(w, r, "worker_id, batch_id and error.code are required")
		return
	}
	if err := s.sched.Fail(r.Context(), req.WorkerID, req.BatchID, req.Error); err != nil {
		s.writeErr(w, r, err)
		return
	}
	_ = writeJSON(w, http.StatusOK, empty)
}
