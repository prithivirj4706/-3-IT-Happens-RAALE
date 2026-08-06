PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS training_jobs (
    job_id              TEXT PRIMARY KEY,
    status              TEXT NOT NULL CHECK (status IN ('queued','training','complete','failed')),
    phase               TEXT,
    rows_received       INTEGER NOT NULL,
    rows_total          INTEGER NOT NULL,
    rows_processed      INTEGER NOT NULL DEFAULT 0,
    rows_failed         INTEGER NOT NULL DEFAULT 0,
    dataset_fingerprint TEXT,
    seed                INTEGER NOT NULL,
    model_version       INTEGER,
    promoted            INTEGER,
    reason              TEXT,
    column_mapping      TEXT,
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    CHECK (rows_processed + rows_failed <= rows_total)
);

CREATE TABLE IF NOT EXISTS row_errors (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL REFERENCES training_jobs(job_id) ON DELETE CASCADE,
    row_index   INTEGER NOT NULL,
    reason      TEXT NOT NULL,
    raw_excerpt TEXT
);
CREATE INDEX IF NOT EXISTS idx_row_errors_job ON row_errors(job_id);

CREATE TABLE IF NOT EXISTS model_versions (
    version                 INTEGER PRIMARY KEY,
    training_job_id         TEXT NOT NULL REFERENCES training_jobs(job_id),
    created_at              TEXT NOT NULL,
    promoted                INTEGER NOT NULL DEFAULT 0,
    promoted_at             TEXT,
    feature_schema_version  INTEGER NOT NULL,
    metrics_path            TEXT NOT NULL,
    model_path              TEXT NOT NULL,
    encoders_path           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id            TEXT NOT NULL,
    created_at            TEXT NOT NULL,
    model_version         INTEGER REFERENCES model_versions(version),
    input_hash            TEXT NOT NULL,
    trending_probability  REAL,
    predicted_label       TEXT,
    grounded              INTEGER NOT NULL,
    ungrounded_reason      TEXT,
    latency_ms            REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);

CREATE TABLE IF NOT EXISTS app_config (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
