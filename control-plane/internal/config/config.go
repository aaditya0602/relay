// Package config loads control plane settings from YAML and the environment.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"go.yaml.in/yaml/v3"
)

type Config struct {
	Listen      string            `yaml:"listen"`
	DatabaseURL string            `yaml:"-"` // RELAY_DATABASE_URL
	WorkerToken string            `yaml:"-"` // RELAY_WORKER_TOKEN
	APIKeys     map[string]string `yaml:"-"` // client id -> key, from RELAY_API_KEYS
	Models      map[string]Model  `yaml:"models"`
	Batching    Batching          `yaml:"batching"`
	Scheduler   Scheduler         `yaml:"scheduler"`
	Leases      Leases            `yaml:"leases"`
	Limits      Limits            `yaml:"limits"`
	Clients     map[string]Quota  `yaml:"clients"` // overrides of Limits.Default
}

type Model struct {
	Kind      string `yaml:"kind"` // embedding or classification
	MaxTokens int    `yaml:"max_tokens"`
}

type Batching struct {
	MaxBatchSize           int  `yaml:"max_batch_size"`
	MaxBatchTokens         int  `yaml:"max_batch_tokens"` // rows * longest row of an interactive batch, 0 = no cap
	MaxWaitMS              int  `yaml:"max_wait_ms"`
	MaxQueueSize           int  `yaml:"max_queue_size"` // interactive items per model
	BackgroundMaxBatchSize int  `yaml:"background_max_batch_size"`
	BackgroundMaxTokens    int  `yaml:"background_max_tokens"`
	LengthAware            bool `yaml:"length_aware"`
}

type Scheduler struct {
	Policy            string `yaml:"policy"`    // fifo, priority, weighted, deadline
	CostUnit          string `yaml:"cost_unit"` // tokens or batches, for weighted
	InteractiveWeight int    `yaml:"interactive_weight"`
	BackgroundWeight  int    `yaml:"background_weight"`
	// ReservedWorkers caps background at (live workers - reserved), never below one.
	ReservedWorkers  int `yaml:"reserved_workers"`
	DeadlineMarginMS int `yaml:"deadline_margin_ms"`
}

type Leases struct {
	LeaseMS          int `yaml:"lease_ms"`
	MaxBatchMS       int `yaml:"max_batch_ms"` // renewals stop after this long
	HeartbeatMS      int `yaml:"heartbeat_ms"`
	OfflineAfterMS   int `yaml:"offline_after_ms"`
	MaxAttempts      int `yaml:"max_attempts"`
	RetryBackoffMS   int `yaml:"retry_backoff_ms"` // doubles per attempt
	ReapIntervalMS   int `yaml:"reap_interval_ms"`
	InteractiveTries int `yaml:"interactive_tries"`
}

type Limits struct {
	MaxBodyBytes     int64 `yaml:"max_body_bytes"`
	MaxJobBodyBytes  int64 `yaml:"max_job_body_bytes"`
	MaxInputBytes    int   `yaml:"max_input_bytes"`
	MaxJobItems      int   `yaml:"max_job_items"`
	DefaultTimeoutMS int   `yaml:"default_timeout_ms"`
	MaxTimeoutMS     int   `yaml:"max_timeout_ms"`
	Default          Quota `yaml:"default"`
}

// Quota limits one client. Zero means unlimited.
type Quota struct {
	RatePerSecond  float64 `yaml:"rate_per_second"`
	Burst          int     `yaml:"burst"`
	MaxQueued      int     `yaml:"max_queued"`       // interactive items waiting
	MaxActiveItems int     `yaml:"max_active_items"` // unfinished background items
}

func MS(v int) time.Duration { return time.Duration(v) * time.Millisecond }

// Default is a complete configuration apart from secrets and the database URL.
func Default() Config {
	return Config{
		Listen: ":8080",
		Models: map[string]Model{
			"minilm": {Kind: "embedding", MaxTokens: 256},
			"sst2":   {Kind: "classification", MaxTokens: 512},
		},
		Batching: Batching{
			MaxBatchSize: 32, MaxBatchTokens: 4096, MaxWaitMS: 10, MaxQueueSize: 1000,
			BackgroundMaxBatchSize: 32, BackgroundMaxTokens: 1024, LengthAware: true,
		},
		Scheduler: Scheduler{
			Policy: "weighted", CostUnit: "tokens",
			InteractiveWeight: 3, BackgroundWeight: 1, DeadlineMarginMS: 50,
		},
		Leases: Leases{
			LeaseMS: 10000, MaxBatchMS: 60000, HeartbeatMS: 2000, OfflineAfterMS: 6000,
			MaxAttempts: 3, RetryBackoffMS: 500, ReapIntervalMS: 1000, InteractiveTries: 2,
		},
		Limits: Limits{
			MaxBodyBytes: 1 << 20, MaxJobBodyBytes: 64 << 20, MaxInputBytes: 32 << 10,
			MaxJobItems: 100000, DefaultTimeoutMS: 5000, MaxTimeoutMS: 60000,
			Default: Quota{RatePerSecond: 500, Burst: 1000, MaxQueued: 500, MaxActiveItems: 500000},
		},
	}
}

// Load reads path over the defaults (skipped when empty), then the environment.
func Load(path string) (Config, error) {
	c := Default()
	if path != "" {
		b, err := os.ReadFile(path)
		if err != nil {
			return c, err
		}
		d := yaml.NewDecoder(bytes.NewReader(b))
		d.KnownFields(true)
		if err := d.Decode(&c); err != nil {
			return c, fmt.Errorf("%s: %w", path, err)
		}
	}
	c.DatabaseURL = os.Getenv("RELAY_DATABASE_URL")
	c.WorkerToken = os.Getenv("RELAY_WORKER_TOKEN")
	c.APIKeys = map[string]string{}
	for _, pair := range strings.Split(os.Getenv("RELAY_API_KEYS"), ",") {
		if pair = strings.TrimSpace(pair); pair == "" {
			continue
		}
		id, key, ok := strings.Cut(pair, ":")
		if !ok || id == "" || key == "" {
			return c, errors.New("RELAY_API_KEYS must look like client:key,client:key")
		}
		c.APIKeys[id] = key
	}
	return c, c.validate()
}

func (c Config) validate() error {
	var errs []error
	check := func(ok bool, msg string) {
		if !ok {
			errs = append(errs, errors.New(msg))
		}
	}
	check(c.DatabaseURL != "", "RELAY_DATABASE_URL is required")
	check(c.WorkerToken != "", "RELAY_WORKER_TOKEN is required")
	check(len(c.APIKeys) > 0, "RELAY_API_KEYS is required")
	check(len(c.Models) > 0, "at least one model is required")
	for name, m := range c.Models {
		check(m.Kind == "embedding" || m.Kind == "classification", "model "+name+": unknown kind")
		check(m.MaxTokens > 0, "model "+name+": max_tokens must be positive")
	}
	b, s, l := c.Batching, c.Scheduler, c.Leases
	check(b.MaxBatchSize > 0 && b.BackgroundMaxBatchSize > 0 && b.BackgroundMaxTokens > 0, "batch limits must be positive")
	check(b.MaxBatchTokens >= 0, "max_batch_tokens must not be negative")
	check(b.MaxQueueSize > 0 && b.MaxWaitMS >= 0, "max_queue_size must be positive and max_wait_ms not negative")
	switch s.Policy {
	case "fifo", "priority", "weighted", "deadline":
	default:
		check(false, "scheduler.policy must be fifo, priority, weighted or deadline")
	}
	check(s.CostUnit == "tokens" || s.CostUnit == "batches", "scheduler.cost_unit must be tokens or batches")
	check(s.InteractiveWeight > 0 && s.BackgroundWeight > 0, "scheduler weights must be positive")
	check(l.LeaseMS > l.HeartbeatMS && l.HeartbeatMS > 0, "lease_ms must exceed heartbeat_ms")
	check(l.OfflineAfterMS > l.HeartbeatMS, "offline_after_ms must exceed heartbeat_ms")
	check(l.MaxAttempts > 0 && l.InteractiveTries > 0 && l.ReapIntervalMS > 0, "attempts and reap interval must be positive")
	m := c.Limits
	check(m.MaxBodyBytes > 0 && m.MaxJobBodyBytes > 0 && m.MaxInputBytes > 0 && m.MaxJobItems > 0, "size limits must be positive")
	check(m.DefaultTimeoutMS > 0 && m.DefaultTimeoutMS <= m.MaxTimeoutMS, "default_timeout_ms must be positive and at most max_timeout_ms")
	return errors.Join(errs...)
}

// QuotaFor returns the client's quota, falling back to the default.
func (c Config) QuotaFor(client string) Quota {
	if q, ok := c.Clients[client]; ok {
		return q
	}
	return c.Limits.Default
}
