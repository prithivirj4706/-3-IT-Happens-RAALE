# Backend Schema

| Field | Value |
| --- | --- |
| **Document** | `05-backend-schema.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | `02-trd.md`, `03-app-flow.md`, `06-implementation-plan.md` |

---

## 1. Purpose

Every persisted shape in the system: the SQLite schema, the filesystem layout of
`./models`, the JSON schemas for `metrics.json` and `MANIFEST.json`, and the config
surface. If it is written to disk, it is defined here.

## 2. Scope

**In scope** — DDL, artifact layout, JSON schemas, config/env vars, retention, migration
approach.

**Out of scope** — how these are computed (`02-trd.md`), how they are exposed over HTTP
(`03-app-flow.md`).

## 3. Storage decision

> **Decision (S-1):** SQLite for operational state (jobs, row errors, version registry,
> prediction log); the filesystem for model artifacts; no separate feature store.
> **Options considered:** Postgres; Redis for job state; a dedicated feature-store service
> (Feast); everything in flat files.
> **Chosen because:** handout §2.7 states a local file is enough at this scale, and
> Part 12's FAQ says explicitly: no separate feature-store service needed. SQLite is one
> file, needs no container of its own, and gives us real transactions for the row-count
> honesty requirement (FR-19) that a flat file cannot.
> **Cost accepted:** single-writer contention under concurrent training — acceptable
> because v1 allows exactly one training job at a time by design (`03-app-flow.md §8`).
> **Would revisit if:** concurrent multi-job training were required.

## 4. Filesystem layout

```
.
├── data/                          read-only bind mount, source CSVs
│   └── .gitignore                 data files never committed
├── models/                        model-store, bind mount, writable
│   ├── MANIFEST.json
│   ├── model_v1.joblib
│   ├── encoders_v1.joblib
│   ├── metrics_v1.json
│   ├── model_v2.joblib
│   ├── encoders_v2.joblib
│   └── metrics_v2.json
├── cache/                         enrichment cache, writable
│   └── tmdb/
│       └── <sha256(natural_key)>.json
└── app.db                         SQLite, writable
```

**No artifact is ever overwritten.** `model_vN` always names a new `N` — the next integer
after the highest existing version, guarded by a lock so two concurrent writers cannot
collide. This is FR-13 and it is load-bearing for the reproducibility marks: if a bad
retrain overwrote `model_v1`, there would be nothing to compare against.

## 5. `MANIFEST.json`

```json
{
  "schema_version": 1,
  "current": 2,
  "versions": [
    {
      "version": 1,
      "created_at": "2026-08-06T17:41:03Z",
      "promoted": false,
      "promoted_at": null,
      "reason_not_promoted": "metrics_below_gate",
      "model_file": "model_v1.joblib",
      "encoders_file": "encoders_v1.joblib",
      "metrics_file": "metrics_v1.json",
      "feature_schema_version": 3,
      "training_job_id": "t3f0"
    },
    {
      "version": 2,
      "created_at": "2026-08-06T18:05:11Z",
      "promoted": true,
      "promoted_at": "2026-08-06T18:05:12Z",
      "reason_not_promoted": null,
      "model_file": "model_v2.joblib",
      "encoders_file": "encoders_v2.joblib",
      "metrics_file": "metrics_v2.json",
      "feature_schema_version": 3,
      "training_job_id": "t3f1"
    }
  ]
}
```

`current` names the promoted version the loader must serve; `null` when nothing has ever
cleared the gate. Written with a temp-file-then-atomic-rename, never edited in place, so a
crash mid-write cannot leave a half-written manifest.

## 6. `encoders_v{N}.joblib` — bundle contents

A single pickled dict (via `joblib.dump`), never a bare object:

```python
{
    "schema_version": 3,                    # == src.features.SCHEMA_VERSION
    "created_at": "2026-08-06T18:05:10Z",
    "column_transformer": ColumnTransformer,   # fitted on TRAIN only
    "category_vocab": {"genre": [...], "language": [...]},
    "tfidf_vectorizer": TfidfVectorizer,       # fitted on TRAIN only, or None if v1 (no text)
    "similarity_index": {
        "matrix": scipy.sparse.csr_matrix,     # TRAIN soup vectors, L2-normalised
        "nn": sklearn.neighbors.NearestNeighbors,
        "row_ids": list[str],
        "titles": list[str],
        "labels": np.ndarray,                  # int8, TRAIN labels only
    },
    "feature_names": [...],                    # output column order, frozen
    "denylist_checked": True,
    "id_source": "tmdb_id",
}
```

Loading validates `schema_version` before anything else touches it — a mismatch is the
`feature_schema_mismatch` readiness failure in `02-trd.md §10`, not a deserialisation crash.

## 7. `metrics_v{N}.json`

```json
{
  "version": 2,
  "trained_at": "2026-08-06T18:05:11Z",
  "seed": 42,
  "split_salt": "raale3-v1",
  "id_source": "tmdb_id",
  "dataset_fingerprint": "a13f9c2e7d4b8091",
  "rows": {"total": 5000, "train": 3512, "val": 744, "test": 744, "excluded": 200},
  "label_definition": "trending_snapshot_join",
  "positive_rate": {"train": 0.081, "val": 0.079, "test": 0.083},
  "model_family": "random_forest",
  "model_params": {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5, "class_weight": "balanced_subsample"},
  "calibration_method": "isotonic",
  "threshold": 0.31,
  "threshold_rule": "f1_max_on_validation",
  "leakage_test": {"passed": true, "shuffled_label_roc_auc": 0.503},
  "test_metrics": {
    "roc_auc": 0.78, "pr_auc": 0.41, "precision": 0.34, "recall": 0.62, "f1": 0.44,
    "accuracy": 0.91, "brier_score": 0.071,
    "confusion_matrix": {"tp": 38, "fp": 74, "tn": 585, "fn": 23}
  },
  "baseline_metrics": {
    "majority_class": {"roc_auc": 0.5, "pr_auc": 0.083, "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.917}
  },
  "feature_set": "v1_metadata_only",
  "feature_count": 47,
  "promotion_gate": {"passed": true, "min_roc_auc": 0.60, "min_pr_auc_lift": 1.2, "actual_pr_auc_lift": 4.94},
  "runtime": {"fit_seconds": 8.2, "eval_seconds": 0.6},
  "reproducibility_check": {"last_verified_at": "2026-08-06T17:20:00Z", "match": true}
}
```

Every field in `01-prd.md §5.1`'s label decision, `02-trd.md §5`'s reproducibility
mechanics, and `02-trd.md §9`'s evaluation protocol is traceable to a key here. This file
**is** the evidence for `REPORT.md §9.4`.

## 8. SQLite schema

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE training_jobs (
    job_id            TEXT PRIMARY KEY,
    status            TEXT NOT NULL CHECK (status IN ('queued','training','complete','failed')),
    phase             TEXT,
    rows_received     INTEGER NOT NULL,
    rows_total        INTEGER NOT NULL,
    rows_processed    INTEGER NOT NULL DEFAULT 0,
    rows_failed       INTEGER NOT NULL DEFAULT 0,
    dataset_fingerprint TEXT,
    seed              INTEGER NOT NULL,
    model_version     INTEGER,
    promoted          INTEGER,               -- NULL until terminal; 0/1 thereafter
    reason            TEXT,                  -- failure or non-promotion reason
    started_at        TEXT NOT NULL,
    finished_at       TEXT,
    CHECK (rows_processed + rows_failed <= rows_total)
);

-- Enforced by application code at the complete transition, not by a trigger:
-- status='complete' implies rows_processed + rows_failed = rows_total.
-- (SQLite CHECK cannot reference the transition; see 05 §9 for the guard.)

CREATE TABLE row_errors (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL REFERENCES training_jobs(job_id) ON DELETE CASCADE,
    row_index   INTEGER NOT NULL,
    reason      TEXT NOT NULL,
    raw_excerpt TEXT                          -- first 200 chars, for debugging; never full PII dump
);
CREATE INDEX idx_row_errors_job ON row_errors(job_id);

CREATE TABLE model_versions (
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

CREATE TABLE predictions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id            TEXT NOT NULL,
    created_at             TEXT NOT NULL,
    model_version          INTEGER REFERENCES model_versions(version),
    input_hash             TEXT NOT NULL,     -- sha256 of the normalised request; no raw PII retained
    trending_probability   REAL,
    predicted_label        TEXT,
    grounded               INTEGER NOT NULL,
    ungrounded_reason       TEXT,
    latency_ms              REAL
);
CREATE INDEX idx_predictions_created ON predictions(created_at);

CREATE TABLE app_config (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);
-- seeded row example: ('active_config_snapshot', '{"oov_max":0.5,...}')
-- written once per process start so /metrics can echo the exact live thresholds
```

### 8.1 Row-count honesty guard

`CHECK (rows_processed + rows_failed <= rows_total)` blocks over-counting at the database
level. The stronger invariant — `status='complete' ⇒ processed + failed = rows_total` —
cannot be a `CHECK` constraint in SQLite because it is conditional on a column value, so
it is enforced in `src/api/jobs.py::mark_complete()`, the **single** function permitted to
set `status='complete'`, and is asserted directly in `tests/test_status_honesty.py`. No
other code path may write `status='complete'`.

### 8.2 Orphan reaping

On process start:

```sql
UPDATE training_jobs
SET status = 'failed', reason = 'orphaned_on_restart', finished_at = :now
WHERE status IN ('queued', 'training');
```

This is what makes H12 (`03-app-flow.md §6.6`) — a container restart mid-training — end in
`failed` with the true processed count instead of a job stuck in `training` forever.

## 9. Config surface

All via environment variables, all with defaults suitable for the hackathon dataset scale,
all echoed (non-secret ones) by `GET /metrics`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SEED` | `42` | Global seed, `02-trd.md §5.2` |
| `SPLIT_SALT` | `raale3-v1` | Hash-split salt, frozen at 5:10 |
| `MIN_TRAIN_ROWS` | `50` | Below this, a run fails rather than fits garbage |
| `MIN_ROC_AUC` | `0.60` | Promotion gate |
| `MIN_PR_AUC_LIFT` | `1.2` | Promotion gate, multiple of base rate |
| `OOV_MAX` | `0.5` | Grounding rule 3 |
| `MIN_NEIGHBOUR_SIM` | `0.10` | Grounding rule 4 |
| `ABSTAIN_BAND` | `0.05` | Grounding rule 5 |
| `PRECISION_FLOOR` | `0.30` | Curator threshold mode, `02-trd.md §7.4` |
| `NEIGHBOUR_K` | `10` | K for `/similar` and the bridge feature |
| `TMDB_API_KEY` | *(unset)* | **Secret.** Enrichment disabled if unset |
| `ENRICHMENT_ENABLED` | `false` | Explicit opt-in, independent of key presence |
| `ENRICHMENT_TIMEOUT_S` | `2.0` | Per-call timeout |
| `CORS_ALLOW_ORIGIN` | `http://localhost:8080` | UI origin |
| `DB_PATH` | `/app/state/app.db` | SQLite location, on the writable volume |
| `MODEL_STORE_PATH` | `/app/models` | Bind mount |
| `DATA_PATH` | `/app/data` | Read-only bind mount |

`TMDB_API_KEY` is the only value in this table that is a secret; it is the only one
excluded from the `/metrics` echo, and it is never written to a log line — enforced by a
logging filter, not by convention.

## 10. Data classification and retention

| Data | Classification | Retention |
| --- | --- | --- |
| Source CSVs in `./data` | Not personal data — public content metadata | Session-lived, read-only |
| `predictions.input_hash` | Derived, non-reversible | Kept indefinitely (small) |
| `row_errors.raw_excerpt` | Truncated to 200 chars, may include a title | Deleted with its parent job on cascade delete, not retained beyond the event |
| `TMDB_API_KEY` | Secret | Never persisted outside the environment |
| Enrichment cache | Public metadata (titles, posters) | 24 h TTL |

No end-user accounts exist, so there is no personal-data surface beyond incidental content
titles in error excerpts — which is why they are truncated rather than stored in full.

## 11. Migration approach

One SQL file, `src/store/schema.sql`, applied idempotently
(`CREATE TABLE IF NOT EXISTS`) on every process start. For a three-hour build this beats a
migration framework outright — Alembic buys nothing here and is one more pinned dependency
and one more thing that can fail on a judge's clean clone. If the schema changes mid-event,
the fix is to delete `app.db` and let it recreate; model artifacts in `./models` are
unaffected because they live outside the database entirely.

## 12. Decisions

> **Decision (S-2):** `row_errors.raw_excerpt` is truncated to 200 characters, not the
> full row.
> **Options considered:** store the full offending row for debugging; store nothing but
> the reason.
> **Chosen because:** the full row is occasionally useful for a judge inspecting a failure,
> but persisting arbitrary uploaded content verbatim and indefinitely is unnecessary
> exposure for a hackathon artifact that gets pushed to a public repo's screenshots/logs.
> A reason string alone is not debuggable when a judge asks "which row, and why".
> **Cost accepted:** very long offending fields are cut off in the error view.
> **Would revisit if:** debugging needs outgrew what 200 characters can show.

> **Decision (S-3):** No table stores model weights or the feature matrix. Those live only
> in `./models` as `joblib` artifacts.
> **Options considered:** BLOB columns in SQLite for artifacts, for one-file portability.
> **Chosen because:** `joblib` artifacts can run to tens of MB; SQLite BLOBs of that size
> hurt WAL performance and make the git-ignored `./models` directory the wrong mental model
> for what's versioned. Filesystem + manifest is simpler to reason about and to `docker cp`
> out for inspection.
> **Cost accepted:** two sources of truth to keep consistent (DB row in `model_versions`,
> files on disk) — reconciled by the loader re-validating the manifest against the
> filesystem on every start, not trusting either alone.
> **Would revisit if:** deployment moved to an environment without a writable filesystem volume.

## 13. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q16 | Does `predictions` need a retention cap (e.g. last 10 000 rows) to bound `app.db` growth during a long demo? Proposal: yes, trim on write past 10k. | C | 6:30 |
| Q17 | Is `dataset_fingerprint` also stored per-row in `training_jobs`, or only in `metrics.json`? Proposal: both, for `/status` visibility. | B | 6:00 |

## 14. Acceptance criteria

- [ ] `schema.sql` applies cleanly to an empty file and is idempotent on a second apply.
- [ ] No path other than `mark_complete()` sets `status='complete'`.
- [ ] `MANIFEST.json` is written via temp-file-then-rename; a killed write never corrupts it.
- [ ] Orphan reaping runs on every process start and is covered by a test.
- [ ] `TMDB_API_KEY` never appears in a log line, DB row, or `/metrics` response.
- [ ] `encoders_v{N}.joblib` round-trips: dump → load → `feature_names` unchanged.
- [ ] Every field referenced in `02-trd.md §5` and `§9` exists in `metrics_v{N}.json`.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial schema, pre-build |
