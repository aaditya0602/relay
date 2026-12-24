// Package core holds the types and interfaces shared by the control plane.
package core

import (
	"context"
	"errors"
	"time"
)

// Class separates latency-sensitive work from throughput work.
type Class uint8

const (
	Interactive Class = iota
	Background
)

func (c Class) String() string {
	if c == Interactive {
		return "interactive"
	}
	return "background"
}

var (
	ErrQueueFull       = errors.New("queue is full")
	ErrQuotaExceeded   = errors.New("client quota exceeded")
	ErrDeadline        = errors.New("deadline exceeded")
	ErrUnknownWorker   = errors.New("unknown worker")
	ErrNotFound        = errors.New("not found")
	ErrJobFinished     = errors.New("job already finished")
	ErrShuttingDown    = errors.New("shutting down")
	ErrIdempotencyUsed = errors.New("idempotency key reused with a different request")
)

// Item is one input to run through a model.
type Item struct {
	ID          string
	ClientID    string
	Model       string
	Class       Class
	Input       string
	EstTokens   int // estimated at admission, capped at the model's max tokens
	Arrived     time.Time
	Deadline    time.Time // zero for background items
	Attempts    int       // dispatches so far, including the current one
	TraceParent string    // W3C traceparent of the originating request, may be empty
}

// Batch is a set of same-model, same-class items leased to one worker.
type Batch struct {
	ID          string
	Model       string
	Class       Class
	WorkerID    string
	Items       []Item
	ClaimedAt   time.Time
	LeaseUntil  time.Time
	TraceParent string
}

// ItemError describes why an item failed. Retryable errors are retried up to
// the configured number of attempts.
type ItemError struct {
	Code      string `json:"code"`
	Message   string `json:"message"`
	Retryable bool   `json:"retryable"`
}

func (e *ItemError) Error() string { return e.Code + ": " + e.Message }

// ItemResult is the outcome of one item. Exactly one of Vector, Label or Err is set.
type ItemResult struct {
	ItemID string
	Vector []float32
	Label  string
	Score  float32
	Err    *ItemError
}

// BatchReport is what a worker sends when it finishes a batch.
type BatchReport struct {
	WorkerID      string
	BatchID       string
	ModelRevision string
	Results       []ItemResult
	TokenizeMS    float64
	InferMS       float64
	TotalMS       float64
	ActualTokens  int // real tokens, excluding padding
	PaddedTokens  int // rows * longest row, i.e. what the model computed over
}

// Outcome is delivered once to the caller of Scheduler.Submit.
type Outcome struct {
	Result        ItemResult
	Err           error // ErrDeadline or ErrShuttingDown; model failures are in Result.Err
	ModelRevision string
	BatchID       string
	BatchSize     int
	QueueTime     time.Duration // admission to final dispatch
}

// Scheduler owns the interactive queues, decides what each worker runs next,
// and forms the batch at the moment a worker claims.
type Scheduler interface {
	// Submit queues an interactive item. The channel is buffered and receives
	// exactly one Outcome. Returns ErrQueueFull or ErrQuotaExceeded.
	Submit(item Item) (<-chan Outcome, error)
	// Abandon drops a queued item whose caller has gone away.
	Abandon(itemID string)
	// Claim blocks until a batch is ready or ctx ends (then nil, nil).
	Claim(ctx context.Context, workerID string, models []string) (*Batch, error)
	// Complete commits results. Results for an expired and reassigned lease are
	// counted as stale and discarded.
	Complete(ctx context.Context, r BatchReport) (accepted, stale int, err error)
	// Fail reports that the whole batch failed.
	Fail(ctx context.Context, workerID, batchID string, cause ItemError) error
	// Renew extends the lease on a batch that is still running.
	Renew(ctx context.Context, workerID, batchID string) error
	// ReleaseWorker returns everything leased to a dead worker to the queue.
	ReleaseWorker(ctx context.Context, workerID string)
}

// BackgroundClaim asks the background store for one batch.
type BackgroundClaim struct {
	BatchID     string
	WorkerID    string
	Model       string
	MaxItems    int
	MaxTokens   int // cap on the sum of EstTokens; the first item is always taken
	LengthAware bool
	Lease       time.Duration
}

// Backlog summarises claimable background work for one model.
type Backlog struct {
	Pending     int
	HeadArrived time.Time // submission time of the oldest claimable item
}

// BackgroundStore is the scheduler's view of durable background work.
type BackgroundStore interface {
	// Backlog must be cheap: it is called on every scheduling decision.
	Backlog(model string) Backlog
	// Changed is signalled (non-blocking, coalesced) when the backlog may have grown.
	Changed() <-chan struct{}
	ClaimBatch(ctx context.Context, c BackgroundClaim) ([]Item, error)
	CompleteBatch(ctx context.Context, r BatchReport) (accepted, stale int, err error)
	FailBatch(ctx context.Context, workerID, batchID string, cause ItemError) error
	RenewLease(ctx context.Context, workerID, batchID string, lease time.Duration) error
	ReleaseWorker(ctx context.Context, workerID string) error
}

// JobState is the lifecycle of a background job.
type JobState string

const (
	JobQueued    JobState = "QUEUED"
	JobRunning   JobState = "RUNNING"
	JobCompleted JobState = "COMPLETED" // all items finished, at least one succeeded
	JobFailed    JobState = "FAILED"    // every item failed
	JobCancelled JobState = "CANCELLED"
)

// Job is the durable record of a background submission.
type Job struct {
	ID         string
	ClientID   string
	Model      string
	State      JobState
	Total      int
	Completed  int
	Failed     int
	CreatedAt  time.Time
	StartedAt  *time.Time
	FinishedAt *time.Time
}

// NewJob is a validated background submission.
type NewJob struct {
	ClientID       string
	Model          string
	Inputs         []string
	EstTokens      []int // same length as Inputs
	IdempotencyKey string
	// MaxActiveItems caps the client's unfinished items; 0 means no cap.
	MaxActiveItems int
}

// StoredResult is one item of a job, in input order.
type StoredResult struct {
	Index         int
	State         string // QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED
	Attempts      int
	ModelRevision string
	Result        *ItemResult // nil until the item has finished
}

// JobStore is the API's view of durable background work. Every lookup is
// scoped to a client; another client's job is ErrNotFound.
type JobStore interface {
	// Create returns the existing job (created=false) when the same client
	// repeats an idempotency key with the same request.
	Create(ctx context.Context, j NewJob) (job Job, created bool, err error)
	Get(ctx context.Context, clientID, jobID string) (Job, error)
	// Results returns up to limit items with Index > after, ordered by Index.
	Results(ctx context.Context, clientID, jobID string, after, limit int) ([]StoredResult, error)
	Cancel(ctx context.Context, clientID, jobID string) (Job, error)
}
