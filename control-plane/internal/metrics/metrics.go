// Package metrics declares every Prometheus series the control plane exports.
package metrics

import "github.com/prometheus/client_golang/prometheus"

type Metrics struct {
	HTTPRequests     *prometheus.CounterVec   // route, status
	InferenceLatency *prometheus.HistogramVec // model, outcome
	QueueDepth       *prometheus.GaugeVec     // model, class
	QueueWait        *prometheus.HistogramVec // model, class
	OldestWait       *prometheus.GaugeVec     // model, class
	Expired          *prometheus.CounterVec   // model
	Batches          *prometheus.CounterVec   // model, class
	BatchSize        *prometheus.HistogramVec // model, class
	Items            *prometheus.CounterVec   // model, class, outcome
	Retries          *prometheus.CounterVec   // model, class, reason
	Tokens           *prometheus.CounterVec   // model, class, kind
	Execution        *prometheus.HistogramVec // model, class
	Workers          *prometheus.GaugeVec     // status
	WorkersLost      prometheus.Counter
	JobsFinished     *prometheus.CounterVec // state
}

// New registers all series with r.
func New(r prometheus.Registerer) *Metrics {
	latency := []float64{.002, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .5, .75, 1, 2, 5, 10, 30, 60}
	counter := func(name, help string, labels ...string) *prometheus.CounterVec {
		c := prometheus.NewCounterVec(prometheus.CounterOpts{Name: name, Help: help}, labels)
		r.MustRegister(c)
		return c
	}
	gauge := func(name, help string, labels ...string) *prometheus.GaugeVec {
		g := prometheus.NewGaugeVec(prometheus.GaugeOpts{Name: name, Help: help}, labels)
		r.MustRegister(g)
		return g
	}
	histogram := func(name, help string, buckets []float64, labels ...string) *prometheus.HistogramVec {
		h := prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: name, Help: help, Buckets: buckets}, labels)
		r.MustRegister(h)
		return h
	}
	m := &Metrics{
		HTTPRequests:     counter("relay_http_requests_total", "HTTP requests by route and status.", "route", "status"),
		InferenceLatency: histogram("relay_inference_latency_seconds", "End-to-end interactive latency.", latency, "model", "outcome"),
		QueueDepth:       gauge("relay_queue_depth", "Items waiting to be dispatched.", "model", "class"),
		QueueWait:        histogram("relay_queue_wait_seconds", "Time from admission to dispatch.", latency, "model", "class"),
		OldestWait:       gauge("relay_oldest_wait_seconds", "Age of the oldest waiting item.", "model", "class"),
		Expired:          counter("relay_expired_total", "Interactive items dropped because their deadline passed.", "model"),
		Batches:          counter("relay_batches_total", "Batches dispatched.", "model", "class"),
		BatchSize:        histogram("relay_batch_size", "Items per dispatched batch.", []float64{1, 2, 4, 8, 16, 32, 64, 128}, "model", "class"),
		Items:            counter("relay_items_total", "Item results received.", "model", "class", "outcome"),
		Retries:          counter("relay_retries_total", "Items returned to the queue.", "model", "class", "reason"),
		Tokens:           counter("relay_tokens_total", "Tokens computed, split into real tokens and padding.", "model", "class", "kind"),
		Execution:        histogram("relay_model_execution_seconds", "Batch execution time reported by workers.", latency, "model", "class"),
		Workers:          gauge("relay_workers", "Registered workers by status.", "status"),
		WorkersLost: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "relay_worker_lost_total", Help: "Workers that stopped sending heartbeats."}),
		JobsFinished: counter("relay_jobs_finished_total", "Background jobs by final state.", "state"),
	}
	r.MustRegister(m.WorkersLost)
	return m
}
