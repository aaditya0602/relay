-- seq is the submission order; items refer to jobs by it to keep their keys small.
CREATE TABLE jobs (
    seq             bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    id              text NOT NULL UNIQUE,
    client_id       text NOT NULL,
    model           text NOT NULL,
    idempotency_key bytea, -- header bytes, not necessarily valid UTF-8
    request_hash    bytea NOT NULL,
    state           text NOT NULL DEFAULT 'QUEUED'
                    CHECK (state IN ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED')),
    total           int NOT NULL CHECK (total > 0),
    completed       int NOT NULL DEFAULT 0,
    failed          int NOT NULL DEFAULT 0,
    cancelled       int NOT NULL DEFAULT 0,
    created_at      timestamptz NOT NULL DEFAULT clock_timestamp(),
    started_at      timestamptz,
    finished_at     timestamptz,
    UNIQUE (client_id, idempotency_key),
    CHECK (completed + failed + cancelled <= total)
);

CREATE INDEX jobs_active ON jobs (client_id) WHERE finished_at IS NULL;

CREATE TABLE job_items (
    job_seq         bigint NOT NULL REFERENCES jobs,
    idx             int NOT NULL,
    model           text NOT NULL,
    input           bytea NOT NULL, -- text cannot hold NUL, which JSON strings may contain
    est_tokens      int NOT NULL,
    state           text NOT NULL DEFAULT 'QUEUED'
                    CHECK (state IN ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED', 'CANCELLED')),
    attempts        int NOT NULL DEFAULT 0,
    next_attempt_at timestamptz, -- set while a retry waits out its backoff
    -- The latest lease. Meaningful only while RUNNING.
    batch_id        text,
    worker_id       text,
    claimed_at      timestamptz,
    lease_until     timestamptz,
    PRIMARY KEY (job_seq, idx)
);

CREATE INDEX job_items_claimable ON job_items (model, job_seq, idx)
    WHERE state = 'QUEUED' AND next_attempt_at IS NULL;
CREATE INDEX job_items_delayed ON job_items (next_attempt_at)
    WHERE state = 'QUEUED' AND next_attempt_at IS NOT NULL;
-- Holds only what workers are running now, so the reaper can afford to scan all of it.
CREATE INDEX job_items_leased ON job_items (batch_id) WHERE state = 'RUNNING';

CREATE TABLE results (
    job_seq        bigint NOT NULL,
    idx            int NOT NULL,
    model_revision text NOT NULL,
    vector         bytea, -- little-endian float32
    label          text,
    score          real,
    error          json, -- not jsonb, which rejects \u0000
    created_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (job_seq, idx),
    FOREIGN KEY (job_seq, idx) REFERENCES job_items,
    CHECK (num_nonnulls(vector, label, error) = 1)
);
