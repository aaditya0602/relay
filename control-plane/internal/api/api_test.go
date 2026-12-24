package api

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/aaditya0602/relay/control-plane/internal/config"
	"github.com/aaditya0602/relay/control-plane/internal/core"
	"github.com/aaditya0602/relay/control-plane/internal/metrics"
	"github.com/aaditya0602/relay/control-plane/internal/registry"
)

type fakeSched struct {
	mu        sync.Mutex
	submit    func(core.Item) (<-chan core.Outcome, error)
	claim     func(context.Context) (*core.Batch, error)
	err       error // returned by Complete, Fail and Renew
	items     []core.Item
	abandoned []string
	failed    []core.ItemError
	released  []string
	renewed   []string
	report    core.BatchReport
}

func (f *fakeSched) Submit(it core.Item) (<-chan core.Outcome, error) {
	f.mu.Lock()
	f.items = append(f.items, it)
	f.mu.Unlock()
	return f.submit(it)
}
func (f *fakeSched) Abandon(id string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.abandoned = append(f.abandoned, id)
}
func (f *fakeSched) Claim(ctx context.Context, _ string, _ []string) (*core.Batch, error) {
	return f.claim(ctx)
}
func (f *fakeSched) Complete(_ context.Context, r core.BatchReport) (int, int, error) {
	f.report = r
	return len(r.Results), 0, f.err
}
func (f *fakeSched) Fail(_ context.Context, _, _ string, c core.ItemError) error {
	f.failed = append(f.failed, c)
	return f.err
}
func (f *fakeSched) Renew(_ context.Context, _, batch string) error {
	f.renewed = append(f.renewed, batch)
	return f.err
}
func (f *fakeSched) ReleaseWorker(_ context.Context, id string) { f.released = append(f.released, id) }

func outcome(o core.Outcome) func(core.Item) (<-chan core.Outcome, error) {
	return func(core.Item) (<-chan core.Outcome, error) {
		ch := make(chan core.Outcome, 1)
		ch <- o
		return ch, nil
	}
}

func never(core.Item) (<-chan core.Outcome, error) { return make(chan core.Outcome), nil }

type fakeJobs struct {
	job     core.Job
	created bool
	results []core.StoredResult
	err     error
	newJob  core.NewJob
}

func (f *fakeJobs) Create(_ context.Context, j core.NewJob) (core.Job, bool, error) {
	f.newJob = j
	return f.job, f.created, f.err
}
func (f *fakeJobs) Get(context.Context, string, string) (core.Job, error) { return f.job, f.err }
func (f *fakeJobs) Results(context.Context, string, string, int, int) ([]core.StoredResult, error) {
	return f.results, f.err
}
func (f *fakeJobs) Cancel(context.Context, string, string) (core.Job, error) { return f.job, f.err }

type env struct {
	h     http.Handler
	sched *fakeSched
	jobs  *fakeJobs
	reg   *registry.Registry
	m     *metrics.Metrics
	logs  *bytes.Buffer
	ready error
}

const (
	key    = "alice-secret"
	worker = "worker-secret"
)

func setup(t *testing.T, edit ...func(*config.Config)) *env {
	t.Helper()
	cfg := config.Default()
	cfg.WorkerToken = worker
	cfg.APIKeys = map[string]string{"alice": key, "bob": "bob-secret"}
	cfg.Limits.MaxBodyBytes, cfg.Limits.MaxJobBodyBytes = 400, 600
	cfg.Limits.MaxInputBytes, cfg.Limits.MaxJobItems = 50, 3
	for _, e := range edit {
		e(&cfg)
	}
	pr := prometheus.NewRegistry()
	e := &env{sched: &fakeSched{submit: never}, jobs: &fakeJobs{}, m: metrics.New(pr), logs: &bytes.Buffer{}}
	e.reg = registry.New(cfg.Leases, e.m)
	e.h = New(cfg, e.sched, e.jobs, e.reg, e.m, pr, func(context.Context) error { return e.ready },
		slog.New(slog.NewJSONHandler(e.logs, nil)))
	return e
}

func (e *env) do(method, path, token, body string) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, strings.NewReader(body))
	if token != "" {
		r.Header.Set("Authorization", "Bearer "+token)
	}
	w := httptest.NewRecorder()
	e.h.ServeHTTP(w, r)
	return w
}

func errorCode(t *testing.T, w *httptest.ResponseRecorder) string {
	t.Helper()
	var body struct {
		Error struct {
			Code      string `json:"code"`
			RequestID string `json:"request_id"`
		} `json:"error"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatalf("status %d, body %q: %v", w.Code, w.Body, err)
	}
	if body.Error.RequestID == "" || body.Error.RequestID != w.Header().Get("X-Request-ID") {
		t.Fatalf("request id %q, header %q", body.Error.RequestID, w.Header().Get("X-Request-ID"))
	}
	return body.Error.Code
}

func expect(t *testing.T, w *httptest.ResponseRecorder, status int, code string) {
	t.Helper()
	if w.Code != status {
		t.Fatalf("status %d, want %d: %s", w.Code, status, w.Body)
	}
	if code != "" {
		if got := errorCode(t, w); got != code {
			t.Fatalf("code %q, want %q", got, code)
		}
	}
	if (status == 429 || status == 503) && w.Header().Get("Retry-After") == "" {
		t.Fatal("missing Retry-After")
	}
}

const ok = `{"model":"minilm","input":"hello"}`

func TestInferenceStatuses(t *testing.T) {
	submitErr := func(err error) func(core.Item) (<-chan core.Outcome, error) {
		return func(core.Item) (<-chan core.Outcome, error) { return nil, err }
	}
	itemErr := func(retry bool) func(core.Item) (<-chan core.Outcome, error) {
		return outcome(core.Outcome{Result: core.ItemResult{Err: &core.ItemError{Code: "x", Message: "m", Retryable: retry}}})
	}
	vec := outcome(core.Outcome{Result: core.ItemResult{Vector: []float32{1}}})
	cases := []struct {
		name   string
		body   string
		submit func(core.Item) (<-chan core.Outcome, error)
		status int
		code   string
	}{
		{"ok", ok, vec, 200, ""},
		{"malformed", `{"model":`, vec, 400, "invalid_request"},
		{"unknown field", `{"model":"minilm","input":"a","x":1}`, vec, 400, "invalid_request"},
		{"trailing", ok + ` {}`, vec, 400, "invalid_request"},
		{"trailing garbage", ok + `x`, vec, 400, "invalid_request"},
		{"no model", `{"input":"a"}`, vec, 400, "invalid_request"},
		{"empty input", `{"model":"minilm","input":""}`, vec, 400, "invalid_request"},
		{"blank input", `{"model":"minilm","input":" \n\t"}`, vec, 400, "invalid_request"},
		{"NUL", `{"model":"minilm","input":"a\u0000b"}`, vec, 400, "invalid_request"},
		{"bad utf8", "{\"model\":\"minilm\",\"input\":\"a\xff\"}", vec, 400, "invalid_request"},
		{"timeout zero", `{"model":"minilm","input":"a","timeout_ms":0}`, vec, 400, "invalid_request"},
		{"timeout large", `{"model":"minilm","input":"a","timeout_ms":60001}`, vec, 400, "invalid_request"},
		{"unknown model", `{"model":"nope","input":"a"}`, vec, 404, "unknown_model"},
		{"input too large", `{"model":"minilm","input":"` + strings.Repeat("a", 51) + `"}`, vec, 413, "too_large"},
		{"body too large", `{"model":"minilm","input":"` + strings.Repeat("a", 500) + `"}`, vec, 413, "too_large"},
		{"padded body", ok + strings.Repeat(" ", 500), vec, 413, "too_large"},
		{"inference failed", ok, itemErr(false), 422, "inference_failed"},
		{"worker failed", ok, itemErr(true), 502, "worker_failed"},
		{"quota", ok, submitErr(core.ErrQuotaExceeded), 429, "quota_exceeded"},
		{"queue full", ok, submitErr(core.ErrQueueFull), 503, "queue_full"},
		{"submit shutdown", ok, submitErr(core.ErrShuttingDown), 503, "shutting_down"},
		{"outcome shutdown", ok, outcome(core.Outcome{Err: core.ErrShuttingDown}), 503, "shutting_down"},
		{"outcome deadline", ok, outcome(core.Outcome{Err: core.ErrDeadline}), 504, "deadline_exceeded"},
		{"timer deadline", `{"model":"minilm","input":"a","timeout_ms":5}`, never, 504, "deadline_exceeded"},
		{"unexpected", ok, submitErr(errors.New("secret detail")), 500, "internal"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			e := setup(t)
			e.sched.submit = c.submit
			w := e.do("POST", "/v1/inference", key, c.body)
			expect(t, w, c.status, c.code)
			if strings.Contains(w.Body.String(), "secret detail") {
				t.Fatal("internal error leaked")
			}
			if c.name == "timer deadline" && len(e.sched.abandoned) != 1 {
				t.Fatal("not abandoned")
			}
		})
	}
}

func TestInferenceResponse(t *testing.T) {
	vector := []float32{0.1, -1.0 / 3, math.MaxFloat32, math.SmallestNonzeroFloat32, 1e-7, 3.1415927, 0}
	e := setup(t)
	e.sched.submit = outcome(core.Outcome{Result: core.ItemResult{Vector: vector}, ModelRevision: "r1",
		BatchSize: 8, QueueTime: 6 * time.Millisecond})
	input := "what is a distributed system?"
	r := httptest.NewRequest("POST", "/v1/inference", strings.NewReader(`{"model":"minilm","input":"`+input+`","timeout_ms":2000}`))
	r.Header.Set("Authorization", "Bearer "+key)
	r.Header.Set("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	w := httptest.NewRecorder()
	e.h.ServeHTTP(w, r)
	expect(t, w, 200, "")
	var res struct {
		RequestID string    `json:"request_id"`
		Revision  string    `json:"model_revision"`
		Embedding []float32 `json:"embedding"`
		Label     *string   `json:"label"`
		QueueMS   float64   `json:"queue_ms"`
		BatchSize int       `json:"batch_size"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(res.Embedding, vector) || res.Label != nil || res.Revision != "r1" || res.QueueMS != 6 || res.BatchSize != 8 {
		t.Fatalf("%s", w.Body)
	}
	it := e.sched.items[0]
	if it.ID != res.RequestID || !strings.HasPrefix(it.ID, "req_") || it.ClientID != "alice" || it.Class != core.Interactive ||
		it.EstTokens != EstimateTokens(input, 256) || it.Deadline.Sub(it.Arrived) != 2*time.Second ||
		!strings.Contains(it.TraceParent, "4bf92f3577b34da6a3ce929d0e0e4736") {
		t.Fatalf("%+v", it)
	}
	if logs := e.logs.String(); strings.Contains(logs, input) || strings.Contains(logs, key) ||
		!strings.Contains(logs, `"route":"POST /v1/inference"`) {
		t.Fatalf("log: %s", logs)
	}
	if n := testutil.ToFloat64(e.m.HTTPRequests.WithLabelValues("POST /v1/inference", "200")); n != 1 {
		t.Fatal("requests counter", n)
	}
	if n := testutil.CollectAndCount(e.m.InferenceLatency); n != 1 {
		t.Fatal("latency series", n)
	}

	e.sched.submit = outcome(core.Outcome{Result: core.ItemResult{Label: "POSITIVE"}})
	w = e.do("POST", "/v1/inference", key, `{"model":"sst2","input":"good"}`)
	expect(t, w, 200, "")
	if b := w.Body.String(); !strings.Contains(b, `"label":"POSITIVE","score":0`) || strings.Contains(b, "embedding") {
		t.Fatal(b)
	}
}

func TestEstimateTokens(t *testing.T) {
	for _, c := range []struct{ n, max, want int }{{1, 256, 3}, {4, 256, 3}, {5, 256, 4}, {4000, 256, 256}} {
		if got := EstimateTokens(strings.Repeat("a", c.n), c.max); got != c.want {
			t.Errorf("%d bytes: %d, want %d", c.n, got, c.want)
		}
	}
}

func TestClientDisconnectAbandons(t *testing.T) {
	e := setup(t)
	ctx, cancel := context.WithCancel(context.Background())
	e.sched.submit = func(it core.Item) (<-chan core.Outcome, error) {
		cancel()
		return never(it)
	}
	r := httptest.NewRequest("POST", "/v1/inference", strings.NewReader(ok)).WithContext(ctx)
	r.Header.Set("Authorization", "Bearer "+key)
	w := httptest.NewRecorder()
	e.h.ServeHTTP(w, r)
	if len(e.sched.abandoned) != 1 || e.sched.abandoned[0] != e.sched.items[0].ID || w.Code != statusClientGone || w.Body.Len() != 0 {
		t.Fatalf("abandoned %v, status %d", e.sched.abandoned, w.Code)
	}
}

func TestAuthSeparation(t *testing.T) {
	e := setup(t)
	clientRoutes := []string{"POST /v1/inference", "POST /v1/jobs", "GET /v1/jobs/j", "GET /v1/jobs/j/results", "POST /v1/jobs/j/cancel"}
	workerRoutes := []string{"POST /internal/workers/register", "POST /internal/workers/heartbeat",
		"POST /internal/workers/claim", "POST /internal/workers/complete", "POST /internal/workers/fail"}
	check := func(routes []string, tokens ...string) {
		for _, route := range routes {
			method, path, _ := strings.Cut(route, " ")
			for _, token := range tokens {
				expect(t, e.do(method, path, token, "{}"), 401, "unauthorized")
			}
		}
	}
	check(clientRoutes, "", "wrong", worker, key+"x")
	check(workerRoutes, "", "wrong", key, "bob-secret")
	r := httptest.NewRequest("GET", "/v1/jobs/j", nil)
	r.Header.Set("Authorization", key)
	w := httptest.NewRecorder()
	e.h.ServeHTTP(w, r)
	expect(t, w, 401, "unauthorized")

	e = setup(t, func(c *config.Config) { c.WorkerToken = "" })
	check(workerRoutes, "")
}

func TestRateLimit(t *testing.T) {
	e := setup(t, func(c *config.Config) { c.Clients = map[string]config.Quota{"alice": {RatePerSecond: 0.1, Burst: 1}} })
	e.sched.submit = outcome(core.Outcome{Result: core.ItemResult{Vector: []float32{1}}})
	expect(t, e.do("POST", "/v1/inference", key, ok), 200, "")
	for _, path := range []string{"/v1/inference", "/v1/jobs"} {
		w := e.do("POST", path, key, ok)
		expect(t, w, 429, "rate_limited")
		if n, _ := strconv.Atoi(w.Header().Get("Retry-After")); n < 1 || n > 10 {
			t.Fatal("Retry-After", n)
		}
	}
	// Reads and other clients are not limited by alice's bucket.
	expect(t, e.do("GET", "/v1/jobs/j", key, ""), 200, "")
	e.sched.submit = outcome(core.Outcome{Result: core.ItemResult{Vector: []float32{1}}})
	expect(t, e.do("POST", "/v1/inference", "bob-secret", ok), 200, "")
}

func TestCreateJob(t *testing.T) {
	cases := []struct {
		name, body string
		created    bool
		err        error
		status     int
		code       string
	}{
		{"new", `{"model":"minilm","inputs":["a","bb"]}`, true, nil, 202, ""},
		{"repeat", `{"model":"minilm","inputs":["a"]}`, false, nil, 200, ""},
		{"no inputs", `{"model":"minilm","inputs":[]}`, true, nil, 400, "invalid_request"},
		{"blank item", `{"model":"minilm","inputs":["a"," "]}`, true, nil, 400, "invalid_request"},
		{"NUL item", `{"model":"minilm","inputs":["\u0000a"]}`, true, nil, 400, "invalid_request"},
		{"unknown field", `{"model":"minilm","inputs":["a"],"input":"a"}`, true, nil, 400, "invalid_request"},
		{"unknown model", `{"model":"z","inputs":["a"]}`, true, nil, 404, "unknown_model"},
		{"too many", `{"model":"minilm","inputs":["a","a","a","a"]}`, true, nil, 413, "too_large"},
		{"item too large", `{"model":"minilm","inputs":["` + strings.Repeat("a", 51) + `"]}`, true, nil, 413, "too_large"},
		{"body too large", `{"model":"minilm","inputs":["` + strings.Repeat("a", 700) + `"]}`, true, nil, 413, "too_large"},
		{"conflict", `{"model":"minilm","inputs":["a"]}`, false, core.ErrIdempotencyUsed, 409, "idempotency_conflict"},
		{"quota", `{"model":"minilm","inputs":["a"]}`, false, core.ErrQuotaExceeded, 429, "quota_exceeded"},
		{"store down", `{"model":"minilm","inputs":["a"]}`, false, errors.New("db"), 500, "internal"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			e := setup(t)
			e.jobs.job = core.Job{ID: "job_1", Model: "minilm", State: core.JobQueued, Total: 2}
			e.jobs.created, e.jobs.err = c.created, c.err
			w := e.do("POST", "/v1/jobs", key, c.body)
			expect(t, w, c.status, c.code)
			if c.status < 300 {
				for _, want := range []string{`"job_id":"job_1"`, `"state":"QUEUED"`, `"pending":2`, `"started_at":null`, `"finished_at":null`} {
					if !strings.Contains(w.Body.String(), want) {
						t.Fatalf("missing %s in %s", want, w.Body)
					}
				}
			}
		})
	}

	e := setup(t)
	r := httptest.NewRequest("POST", "/v1/jobs", strings.NewReader(`{"model":"minilm","inputs":["abcde"]}`))
	r.Header.Set("Authorization", "Bearer "+key)
	r.Header.Set("Idempotency-Key", "k1")
	e.h.ServeHTTP(httptest.NewRecorder(), r)
	j := e.jobs.newJob
	if j.ClientID != "alice" || j.IdempotencyKey != "k1" || !slices.Equal(j.EstTokens, []int{4}) || j.MaxActiveItems != 500000 {
		t.Fatalf("%+v", j)
	}
}

func TestJobLookups(t *testing.T) {
	e := setup(t)
	e.jobs.job = core.Job{ID: "job_1", State: core.JobCancelled, Total: 4, Completed: 1}
	for _, path := range []string{"/v1/jobs/job_1", "/v1/jobs/job_1/results"} {
		expect(t, e.do("GET", path, key, ""), 200, "")
	}
	w := e.do("POST", "/v1/jobs/job_1/cancel", key, "")
	expect(t, w, 200, "")
	if !strings.Contains(w.Body.String(), `"pending":0`) {
		t.Fatal(w.Body)
	}
	expect(t, e.do("GET", "/v1/jobs/a%00b", key, ""), 404, "not_found")
	for _, q := range []string{"limit=0", "limit=1001", "limit=x", "after=-2", "after=x"} {
		expect(t, e.do("GET", "/v1/jobs/job_1/results?"+q, key, ""), 400, "invalid_request")
	}
	e.jobs.err = core.ErrNotFound
	expect(t, e.do("GET", "/v1/jobs/job_1", key, ""), 404, "not_found")
	expect(t, e.do("GET", "/v1/jobs/job_1/results", key, ""), 404, "not_found")
	expect(t, e.do("POST", "/v1/jobs/job_1/cancel", key, ""), 404, "not_found")
	e.jobs.err = core.ErrJobFinished
	expect(t, e.do("POST", "/v1/jobs/job_1/cancel", key, ""), 409, "job_finished")
	expect(t, e.do("GET", "/v1/nothing", key, ""), 404, "not_found")
	if n := testutil.ToFloat64(e.m.HTTPRequests.WithLabelValues("unmatched", "404")); n != 1 {
		t.Fatal("unmatched route label", n)
	}
	if n := testutil.ToFloat64(e.m.HTTPRequests.WithLabelValues("GET /v1/jobs/{job_id}", "404")); n != 2 {
		t.Fatal("route pattern label", n)
	}
}

func TestJobResultsPaging(t *testing.T) {
	e := setup(t)
	e.jobs.job = core.Job{ID: "job_1", State: core.JobRunning, Total: 4}
	e.jobs.results = []core.StoredResult{
		{Index: 0, State: "COMPLETED", Attempts: 1, ModelRevision: "r", Result: &core.ItemResult{Vector: []float32{0.1}}},
		{Index: 1, State: "FAILED", Attempts: 3, Result: &core.ItemResult{Err: &core.ItemError{Code: "c", Message: "m"}}},
		{Index: 2, State: "COMPLETED", Result: &core.ItemResult{Label: "NEG", Score: 0.5}},
	}
	w := e.do("GET", "/v1/jobs/job_1/results?after=-1&limit=3", key, "")
	expect(t, w, 200, "")
	want := `{"job_id":"job_1","state":"RUNNING","next_after":2,"items":[` +
		`{"index":0,"state":"COMPLETED","attempts":1,"model_revision":"r","embedding":[0.1]},` +
		`{"index":1,"state":"FAILED","attempts":3,"error":{"code":"c","message":"m"}},` +
		`{"index":2,"state":"COMPLETED","attempts":0,"label":"NEG","score":0.5}]}`
	if w.Body.String() != want {
		t.Fatalf("got %s", w.Body)
	}
	e.jobs.results = []core.StoredResult{{Index: 3, State: "QUEUED"}}
	w = e.do("GET", "/v1/jobs/job_1/results?after=2", key, "")
	if !strings.Contains(w.Body.String(), `"next_after":null`) {
		t.Fatal(w.Body)
	}
	e.jobs.results = nil
	w = e.do("GET", "/v1/jobs/job_1/results?after=3", key, "")
	if !strings.Contains(w.Body.String(), `"next_after":null,"items":[]`) {
		t.Fatal(w.Body)
	}
}

func register(t *testing.T, e *env) {
	t.Helper()
	w := e.do("POST", "/internal/workers/register", worker,
		`{"worker_id":"w1","device":"cpu","runtime":"torch","models":[{"name":"minilm","revision":"r","kind":"embedding"}]}`)
	expect(t, w, 200, "")
	if w.Body.String() != `{"heartbeat_ms":2000,"lease_ms":10000}` {
		t.Fatal(w.Body)
	}
}

func TestRegisterAndHeartbeat(t *testing.T) {
	e := setup(t)
	beat := func(status, batch string) *httptest.ResponseRecorder {
		return e.do("POST", "/internal/workers/heartbeat", worker,
			`{"worker_id":"w1","status":"`+status+`","batch_id":`+batch+`,"cpu_percent":87.5,"rss_bytes":512000000}`)
	}
	expect(t, beat("available", "null"), 404, "unknown_worker")
	expect(t, e.do("POST", "/internal/workers/register", worker, `{"worker_id":"w1"}`), 400, "invalid_request")
	register(t, e)
	expect(t, beat("sleeping", "null"), 400, "invalid_request")
	expect(t, beat("available", "null"), 200, "")
	e.sched.err = core.ErrNotFound
	expect(t, beat("running", `"b-gone"`), 200, "")
	if !slices.Equal(e.sched.renewed, []string{"b-gone"}) {
		t.Fatal(e.sched.renewed)
	}
	expect(t, beat("offline", "null"), 200, "")
	if _, found := e.reg.Get("w1"); found || !slices.Equal(e.sched.released, []string{"w1"}) {
		t.Fatal("offline must remove and release")
	}
}

func claimBatch(context.Context) (*core.Batch, error) {
	return &core.Batch{ID: "b-1", Model: "minilm", Class: core.Interactive, TraceParent: "00-t",
		Items: []core.Item{{ID: "req_1", Input: "text"}}}, nil
}

const claimBody = `{"worker_id":"w1","wait_ms":20}`

func TestClaim(t *testing.T) {
	e := setup(t)
	e.sched.claim = claimBatch
	expect(t, e.do("POST", "/internal/workers/claim", worker, claimBody), 404, "unknown_worker")
	register(t, e)
	expect(t, e.do("POST", "/internal/workers/claim", worker, `{"worker_id":"w1","wait_ms":-1}`), 400, "invalid_request")
	w := e.do("POST", "/internal/workers/claim", worker, claimBody)
	expect(t, w, 200, "")
	want := `{"batch_id":"b-1","model":"minilm","class":"interactive","lease_ms":10000,"traceparent":"00-t","items":[{"id":"req_1","input":"text"}]}`
	if w.Body.String() != want || len(e.sched.failed) != 0 {
		t.Fatal(w.Body, e.sched.failed)
	}

	// The long poll ends at wait_ms, and the wait is capped.
	e.sched.claim = func(ctx context.Context) (*core.Batch, error) { <-ctx.Done(); return nil, nil }
	expect(t, e.do("POST", "/internal/workers/claim", worker, claimBody), 204, "")
	e.sched.claim = func(ctx context.Context) (*core.Batch, error) {
		if d, ok := ctx.Deadline(); !ok || time.Until(d) > maxClaimWait {
			t.Error("wait not capped")
		}
		return nil, nil
	}
	expect(t, e.do("POST", "/internal/workers/claim", worker, `{"worker_id":"w1","wait_ms":9223372036854775807}`), 204, "")

	e.sched.claim = func(context.Context) (*core.Batch, error) { return nil, core.ErrShuttingDown }
	expect(t, e.do("POST", "/internal/workers/claim", worker, claimBody), 503, "shutting_down")
}

type brokenWriter struct{ *httptest.ResponseRecorder }

func (brokenWriter) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

type brokenFlush struct{ *httptest.ResponseRecorder }

func (brokenFlush) FlushError() error { return io.ErrClosedPipe }

func TestClaimUndelivered(t *testing.T) {
	cases := map[string]func(*env){
		"write fails": func(e *env) { e.serveClaim(context.Background(), brokenWriter{httptest.NewRecorder()}) },
		"flush fails": func(e *env) { e.serveClaim(context.Background(), brokenFlush{httptest.NewRecorder()}) },
		"client gone": func(e *env) {
			ctx, cancel := context.WithCancel(context.Background())
			e.sched.claim = func(context.Context) (*core.Batch, error) { cancel(); return claimBatch(ctx) }
			e.serveClaim(ctx, httptest.NewRecorder())
		},
	}
	for name, run := range cases {
		t.Run(name, func(t *testing.T) {
			e := setup(t)
			e.sched.claim = claimBatch
			register(t, e)
			run(e)
			if len(e.sched.failed) != 1 || !e.sched.failed[0].Retryable {
				t.Fatalf("failed: %+v", e.sched.failed)
			}
		})
	}
}

func (e *env) serveClaim(ctx context.Context, w http.ResponseWriter) {
	r := httptest.NewRequest("POST", "/internal/workers/claim", strings.NewReader(claimBody)).WithContext(ctx)
	r.Header.Set("Authorization", "Bearer "+worker)
	e.h.ServeHTTP(w, r)
}

func b64(values ...float32) string {
	var raw []byte
	for _, v := range values {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
	}
	return base64.StdEncoding.EncodeToString(raw)
}

func TestComplete(t *testing.T) {
	e := setup(t)
	post := func(results string) *httptest.ResponseRecorder {
		return e.do("POST", "/internal/workers/complete", worker, `{"worker_id":"w1","batch_id":"b-1","model_revision":"r",`+
			`"tokenize_ms":1.2,"infer_ms":20.4,"total_ms":22,"actual_tokens":210,"padded_tokens":256,"results":[`+results+`]}`)
	}
	w := post(`{"id":"a","vector_b64":"` + b64(0.1, -2) + `"},{"id":"b","label":"POSITIVE","score":0.98},` +
		`{"id":"c","error":{"code":"invalid_input","message":"m","retryable":false}}`)
	expect(t, w, 200, "")
	got := e.sched.report
	if w.Body.String() != `{"accepted":3,"stale":0}` || !slices.Equal(got.Results[0].Vector, []float32{0.1, -2}) ||
		got.Results[1].Label != "POSITIVE" || got.Results[2].Err.Code != "invalid_input" || got.PaddedTokens != 256 || got.ModelRevision != "r" {
		t.Fatalf("%s %+v", w.Body, got)
	}
	for _, bad := range []string{
		`{"id":"a","vector_b64":"!!"}`,
		`{"id":"a","vector_b64":""}`,
		`{"id":"a","vector_b64":"AAAAAAA="}`,
		`{"id":"a","vector_b64":"` + b64(float32(math.NaN())) + `"}`,
		`{"id":"a","vector_b64":"` + b64(1, float32(math.Inf(-1))) + `"}`,
		`{"id":"a"}`,
		`{"id":"a","label":"x","vector_b64":"` + b64(1) + `"}`,
		`{"label":"x"}`,
	} {
		expect(t, post(bad), 400, "invalid_request")
	}
	expect(t, e.do("POST", "/internal/workers/complete", worker, `{"worker_id":"w1","batch_id":"b","actual_tokens":-1}`), 400, "invalid_request")
	e.sched.err = core.ErrUnknownWorker
	expect(t, post(""), 404, "unknown_worker")
}

func TestFail(t *testing.T) {
	e := setup(t)
	body := `{"worker_id":"w1","batch_id":"b-1","error":{"code":"out_of_memory","message":"m","retryable":true}}`
	w := e.do("POST", "/internal/workers/fail", worker, body)
	expect(t, w, 200, "")
	if w.Body.String() != "{}" || e.sched.failed[0].Code != "out_of_memory" || !e.sched.failed[0].Retryable {
		t.Fatal(w.Body, e.sched.failed)
	}
	expect(t, e.do("POST", "/internal/workers/fail", worker, `{"worker_id":"w1"}`), 400, "invalid_request")
	e.sched.err = core.ErrUnknownWorker
	expect(t, e.do("POST", "/internal/workers/fail", worker, body), 404, "unknown_worker")
}

func TestOperationalAndPanic(t *testing.T) {
	e := setup(t)
	expect(t, e.do("GET", "/healthz", "", ""), 200, "")
	expect(t, e.do("GET", "/readyz", "", ""), 200, "")
	w := e.do("GET", "/metrics", "", "")
	if w.Code != 200 || !strings.Contains(w.Body.String(), "relay_http_requests_total") {
		t.Fatal(w.Code)
	}
	e.ready = errors.New("db down")
	expect(t, e.do("GET", "/readyz", "", ""), 503, "not_ready")
	e.sched.submit = func(core.Item) (<-chan core.Outcome, error) { panic("boom") }
	expect(t, e.do("POST", "/v1/inference", key, ok), 500, "internal")
}

func TestDrain(t *testing.T) {
	e := setup(t)
	result := make(chan core.Outcome, 1)
	submitted := make(chan struct{})
	e.sched.submit = func(core.Item) (<-chan core.Outcome, error) { close(submitted); return result, nil }
	polling := make(chan struct{})
	e.sched.claim = func(ctx context.Context) (*core.Batch, error) { close(polling); <-ctx.Done(); return nil, nil }
	register(t, e)

	inference, claim := make(chan int, 1), make(chan int, 1)
	go func() { inference <- e.do("POST", "/v1/inference", key, ok).Code }()
	go func() {
		claim <- e.do("POST", "/internal/workers/claim", worker, `{"worker_id":"w1","wait_ms":30000}`).Code
	}()
	<-submitted
	<-polling

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	drained := make(chan struct{})
	d := e.h.(interface{ Drain(context.Context) })
	go func() { d.Drain(ctx); close(drained) }()
	for e.do("GET", "/readyz", "", "").Code != 503 {
		time.Sleep(time.Millisecond)
	}
	expect(t, e.do("POST", "/v1/inference", key, ok), 503, "shutting_down")
	expect(t, e.do("POST", "/v1/jobs", key, ok), 503, "shutting_down")
	select {
	case <-drained:
		t.Fatal("drained with a request in flight")
	case <-claim:
		t.Fatal("claim ended while work was still in flight")
	case <-time.After(30 * time.Millisecond):
	}
	result <- core.Outcome{Result: core.ItemResult{Vector: []float32{1}}}
	if code := <-inference; code != 200 {
		t.Fatal("in-flight request got", code)
	}
	if code := <-claim; code != 204 {
		t.Fatal("claim got", code)
	}
	<-drained
}
