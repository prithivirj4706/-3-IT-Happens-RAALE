# Application Flow

| Field | Value |
| --- | --- |
| **Document** | `03-app-flow.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | `01-prd.md`, `02-trd.md`, `04-uiux-design-brief.md`, `05-backend-schema.md` |

---

## 1. Purpose

Every path a request can take through the system, including the ones that fail. This is
the document the API owner and the UI owner build against, and it is what a judge's
`curl` session is checked against.

## 2. Scope

**In scope** — screen inventory, navigation, the six endpoint contracts, the job state
machine, the readiness state machine, error paths, and the polling protocol.

**Out of scope** — visual design (`04`), DDL (`05`), ML internals (`02`).

## 3. Definitions

| Term | Meaning |
| --- | --- |
| **Screen** | A distinct view in the single-page UI. There is no router; screens are panels shown/hidden. |
| **Job** | One training run, identified by `job_id`. |
| **Poll cycle** | The UI's repeated `GET /status` while a job is not terminal. |
| **Terminal state** | `complete` or `failed`. Polling stops. |

## 4. Screen inventory

One page, four panels. No routing, no navigation chrome — the whole product fits above
two folds.

| Panel | Always visible | Purpose |
| --- | --- | --- |
| **P0 — Status bar** | yes | Model version, health state, held-out metrics summary. The honesty ribbon. |
| **P1 — Score content** | yes (default) | The metadata form and the score card. The primary job. |
| **P2 — Train** | yes | CSV upload, job progress, per-run metrics. |
| **P3 — Evidence** | after a score | Neighbour strip and `top_features`. |

```mermaid
flowchart LR
    LOAD([page load]) --> P0
    P0 -->|health: ok| READY["banner: ready · model rf_v3"]
    P0 -->|health: not ok| BLOCKED["banner: no model trained yet<br/>P1 submit disabled with a reason"]
    BLOCKED --> P2
    READY --> P1
    P1 -->|POST /predict| SCORE["score card"]
    SCORE --> P3
    P2 -->|POST /train| POLL["poll /status"]
    POLL -->|complete + promoted| P0
    POLL -->|failed| ERRP["failure panel with reason + row errors"]
```

**The blocked state is a feature, not a dead end.** A cold start must tell the user
*why* they cannot score and point them at the train panel. It must not present an enabled
form that returns a mystery.

## 5. Endpoint contracts

The shapes in §5.1–§5.4 are **frozen at 5:10** and match handout Part 4 literally. Fields
beyond the handout's are additive and optional for a consumer; none of the handout's
fields are renamed, retyped, or omitted.

### 5.1 `POST /train`

Accepts `multipart/form-data` with a `file` part, or `application/json` with a
server-side path.

```http
POST /train
Content-Type: multipart/form-data; boundary=...
file=@data/train.csv
```

```json
202 Accepted
{
  "job_id": "t3f1",
  "rows_received": 5000,
  "status": "queued"
}
```

Additive fields: `column_mapping_applied`, `dataset_fingerprint`, `seed`.

| Failure | Status | Body |
| --- | --- | --- |
| No file part and no `dataset_path` | 400 | `{"error":"no_input","detail":"provide a file upload or dataset_path"}` |
| Zero-byte file | 400 | `{"error":"empty_file"}` |
| Not parseable as CSV | 400 | `{"error":"unparseable_csv","detail":"<parser message>"}` |
| A job is already running | 409 | `{"error":"job_in_progress","job_id":"t3f0"}` |

Header-only CSVs are **not** rejected here — they return 202 and then fail in the job, so
that `rows_received: 0` and `status: "failed"` are observable through `/status`, as handout
§6.5 requires.

### 5.2 `GET /status`

```http
GET /status?job_id=t3f1
```

```json
200 OK
{
  "job_id": "t3f1",
  "status": "training",
  "rows_total": 5000,
  "rows_processed": 3200,
  "rows_failed": 4
}
```

Additive: `phase` (`cleaning|splitting|fitting_encoders|building_index|training|calibrating|evaluating|writing`),
`started_at`, `elapsed_s`, `model_version` (once written), `promoted` (bool), `reason` (on failure),
`row_error_sample` (first 10).

Unknown `job_id` → `404 {"error":"unknown_job"}`.

**Invariant, tested:** `status == "complete"` implies
`rows_processed + rows_failed == rows_total == rows_received`. Handout §6.5 names this as
a trap and the requirement table (7.1 #5) marks it.

### 5.3 `GET /health`

```json
200 OK
{
  "status": "ok",
  "model_loaded": true,
  "enrichment_api_connected": true
}
```

```json
503 Service Unavailable
{
  "status": "degraded",
  "model_loaded": false,
  "enrichment_api_connected": false,
  "reason": "no_model_loaded"
}
```

`reason` ∈ `no_model_loaded | model_load_failed | feature_schema_mismatch |
metrics_below_gate | canary_failed`.

Additive: `model_version`, `feature_schema_version`, `uptime_s`.

`enrichment_api_connected` is `null` when enrichment is disabled by configuration, and it
never affects `status` — see `02-trd.md §11`.

### 5.4 `POST /predict`

```json
POST /predict
{
  "title": "Midnight Run",
  "genre": "Thriller",
  "duration_minutes": 24,
  "upload_time": "2026-08-06T18:30:00Z",
  "language": "en",
  "tags": ["suspense", "indie", "short-film"]
}
```

```json
200 OK
{
  "trending_probability": 0.71,
  "predicted_label": "trending",
  "model_version": "rf_v3",
  "top_features": ["genre=Thriller", "upload_hour=18", "tag_count=3"],
  "grounded": true
}
```

Additive: `ungrounded_reason` (null when grounded), `threshold`, `metrics_summary`
(`{pr_auc, roc_auc, precision, recall, f1, base_rate}`), `neighbour_summary`
(`{k, trending_rate, max_similarity}`), `oov_report`, `enrichment_used`, `request_id`,
`latency_ms`.

**Ungrounded response — same 200, same shape:**

```json
{
  "trending_probability": 0.48,
  "predicted_label": "uncertain",
  "model_version": "rf_v3",
  "top_features": [],
  "grounded": false,
  "ungrounded_reason": "unseen_categories",
  "detail": "genre='Mumblecore' was not seen during training"
}
```

Ungrounded is **not** an HTTP error. It is a successful, correct answer to a question the
model cannot confidently answer. Returning 4xx/5xx here would train every consumer to
treat "I don't know" as a bug.

| Failure | Status | Body |
| --- | --- | --- |
| Missing required field | 422 | `{"error":"validation_error","fields":{"genre":"field required"}}` |
| `duration_minutes <= 0` | 422 | `{"error":"validation_error","fields":{"duration_minutes":"must be > 0"}}` |
| Unparseable `upload_time` | 422 | `{"error":"validation_error","fields":{"upload_time":"expected ISO-8601"}}` |
| Body is not JSON | 400 | `{"error":"bad_request"}` |

### 5.5 `GET /metrics` (additive)

Held-out metrics for the currently promoted version, the majority-class baseline, and the
active configuration (threshold, `OOV_MAX`, `MIN_NEIGHBOUR_SIM`, `ABSTAIN_BAND`, seed,
split salt). Powers panel P0 and lets a judge read the operating configuration without the
source. `503` when no model is promoted.

### 5.6 `GET /similar` (additive — the recommendation surface)

```http
GET /similar?title=Midnight+Run&genre=Thriller&language=en&tags=suspense,indie&k=8
```

```json
200 OK
{
  "k": 8,
  "neighbour_trending_rate": 0.62,
  "max_similarity": 0.41,
  "model_version": "rf_v3",
  "neighbours": [
    {"title": "Night Shift", "similarity": 0.41, "trended": true,  "genre": "Thriller", "language": "en"},
    {"title": "The Long Drive", "similarity": 0.38, "trended": false, "genre": "Drama", "language": "en"}
  ]
}
```

Neighbours are drawn from the **training split only**, so this view never reveals a test
label — which also means it cannot be used to reverse-engineer the held-out evaluation.

### 5.7 `GET /models` and `POST /models/{version}/promote` (stretch)

List every registered version with metrics and `is_current`; promote a prior version to
roll back a bad retrain without retraining. Handout stretch goal 7.2.

## 6. Flows

### 6.1 Cold start — first run on a judge's machine

```mermaid
sequenceDiagram
    autonumber
    actor J as Judge
    participant C as docker compose
    participant A as api
    participant U as ui

    J->>C: docker compose up
    C->>A: start
    A->>A: read MANIFEST.json — absent
    A->>A: state = NoModel (does NOT exit)
    A-->>C: listening on :8000
    C->>U: start nginx on :8080
    J->>U: open http://localhost:8080
    U->>A: GET /health
    A-->>U: 503 {status:"degraded", reason:"no_model_loaded"}
    U->>U: banner "No model trained yet"; P1 submit disabled with reason
    J->>A: curl POST /predict  (the honesty check)
    A-->>J: 200 {grounded:false, predicted_label:"unknown",<br/>ungrounded_reason:"no_model_loaded"}
```

Requirement 7.1 #4 is checked exactly here, and it is checked *before* anyone trains
anything. Serving a confident score, or a stack trace, at this moment fails it.

### 6.2 Training with live progress

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant UI
    participant A as api
    participant J as job runner
    participant D as app.db

    U->>UI: choose train.csv, click Train
    UI->>A: POST /train (multipart)
    A->>A: parse header, count rows -> rows_received=5000
    A->>D: INSERT job(queued)
    A-->>UI: 202 {job_id:"t3f1", rows_received:5000, status:"queued"}
    UI->>UI: show progress bar at 0 / 5000

    loop every 750 ms until terminal
        UI->>A: GET /status?job_id=t3f1
        A->>D: SELECT job
        A-->>UI: {status, rows_processed, rows_failed, phase}
        UI->>UI: bar = (processed+failed)/total; caption = phase
    end

    J->>D: status=complete, model_version=v1, promoted=true
    UI->>A: GET /status -> complete
    UI->>A: GET /health
    A-->>UI: 200 {status:"ok", model_loaded:true}
    UI->>A: GET /metrics
    A-->>UI: held-out metrics + baseline
    UI->>UI: enable P1; render metrics in P0
```

Poll interval 750 ms, backing off to 3 s after 60 s. Polling stops on any terminal state
and on three consecutive network errors, which surface as a visible "lost contact with the
API" message rather than a silently frozen bar.

> **Decision (F-1):** Poll `/status`, not Server-Sent Events or WebSockets.
> **Options considered:** SSE, WebSocket, long-poll.
> **Chosen because:** `GET /status` is a mandated endpoint we must build and expose
> regardless. Polling it needs six lines of JavaScript, no extra server machinery, and it
> works through any proxy. SSE would mean an endpoint nobody grades plus reconnection logic.
> **Cost accepted:** up to 750 ms of staleness in the bar, and idle request volume.
> **Would revisit if:** training runs exceeded ~10 minutes.

### 6.3 Scoring — grounded

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant UI
    participant A as api
    participant FP as feature pipeline
    participant M as model

    U->>UI: fill form, submit
    UI->>UI: render the exact JSON being sent (the preview — FR-23)
    UI->>A: POST /predict
    A->>A: pydantic validation
    A->>FP: transform(record)   [transform only, never fit]
    FP-->>A: vector + oov_report
    A->>FP: neighbours(vector, k=10)
    FP-->>A: neighbour_trending_rate, max_similarity, support
    A->>M: predict_proba -> p=0.71
    A->>A: grounding rules — all clear
    A->>A: top_features from calibrated coefficients
    A-->>UI: 200 grounded payload
    UI->>UI: score card + metrics + neighbour strip (P3)
    A->>A: log prediction row (fire-and-forget)
```

The preview step is not decoration. It closes the gap between "what I typed" and "what the
server parsed", which is where most demo failures actually live.

### 6.4 Scoring — ungrounded (unseen category)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant UI
    participant A as api
    participant FP as feature pipeline

    U->>UI: genre = "Mumblecore" (never seen in training)
    UI->>A: POST /predict
    A->>FP: transform
    FP-->>A: vector with genre -> __other__; oov_ratio = 0.5
    A->>A: rule 3 fires: oov_ratio > OOV_MAX
    A-->>UI: 200 {grounded:false, predicted_label:"uncertain",<br/>ungrounded_reason:"unseen_categories",<br/>detail:"genre='Mumblecore' was not seen during training"}
    UI->>UI: amber "Not enough signal" card<br/>probability shown as an uncommitted estimate<br/>NOT the green/red score treatment
```

### 6.5 Training failure — malformed rows

```mermaid
flowchart TD
    A["POST /train — 5000 rows received"] --> B["job: training"]
    B --> C{"per-row coercion"}
    C -->|ok| D["rows_processed++"]
    C -->|fail| E["rows_failed++<br/>INSERT row_errors(index, reason)"]
    D & E --> F{"all rows consumed?"}
    F -->|no| C
    F -->|yes| G{"rows_processed >= MIN_TRAIN_ROWS (50)?"}
    G -->|no| H["status=failed<br/>reason=insufficient_valid_rows"]
    G -->|yes| I{"label has both classes?"}
    I -->|no| J["status=failed<br/>reason=single_class_label"]
    I -->|yes| K["fit · calibrate · evaluate"]
    K --> L{"promotion gate"}
    L -->|pass| M["status=complete, promoted=true<br/>hot-swap served model"]
    L -->|fail| N["status=complete, promoted=false<br/>reason=metrics_below_gate<br/>previous model still served"]
```

`status: complete, promoted: false` is deliberately distinguished from `failed`. The run
succeeded; the *model* was not good enough. Collapsing those two into one state would hide
which of the pipeline and the model went wrong.

### 6.6 Hostile-input matrix (handout §6.7)

Each row is an automated test in `tests/test_hostile.py` **and** a manual `curl` in the
pre-freeze checklist.

| # | Input | Expected | Fails if |
| --- | --- | --- | --- |
| H1 | Empty CSV (0 bytes) | `400 empty_file` | 500, or a job that hangs |
| H2 | Header row, zero data rows | `202` then `failed / no_data_rows` | Reports `complete` |
| H3 | `/predict` missing `genre` | `422` naming `genre` | 500 or a silent default |
| H4 | `/predict` with unseen genre | `200 grounded:false` | A confident label |
| H5 | `/predict` before any training | `200 grounded:false / no_model_loaded` | 500 or a fabricated score |
| H6 | CSV with 3 of 5000 rows malformed | `complete`, `rows_failed: 3`, trains on 4997 | `rows_failed: 0` or a total abort |
| H7 | CSV with one label class only | `failed / single_class_label` | A "trained" 100%-accuracy model |
| H8 | `duration_minutes: -5` | `422` | Clipped and silently scored |
| H9 | `tags` as a string, not a list | `422` with a message naming the expected type | Coerced silently to characters |
| H10 | Two `/train` calls at once | Second gets `409 job_in_progress` | Two runs racing on one manifest |
| H11 | TMDB unreachable during training | Completes with `enrichment_used: false` | Job fails |
| H12 | Container restart mid-training | Orphan job reaped to `failed` on startup | Stuck on `training` forever |

## 7. State machines

### 7.1 Job

```mermaid
stateDiagram-v2
    [*] --> queued: POST /train accepted
    queued --> training: runner picks up
    training --> complete: all rows accounted for + evaluation written
    training --> failed: unrecoverable error / no valid rows / single class
    queued --> failed: reaped as orphan on startup
    training --> failed: reaped as orphan on startup
    complete --> [*]
    failed --> [*]
```

`complete` carries `promoted: true | false`. There is no `cancelled` state in v1; a
`POST /train/{job_id}/cancel` is listed as an open question, not built.

### 7.2 Model readiness

See `02-trd.md §10`. UI mapping:

| API state | `/health` | Banner | P1 submit |
| --- | --- | --- | --- |
| `NoModel` | 503 `no_model_loaded` | "No model trained yet — train one below" | disabled, with the reason inline |
| `Degraded` (load failed) | 503 `model_load_failed` | "Model artifact could not be loaded" | disabled |
| `Degraded` (below gate) | 503 `metrics_below_gate` | "Last run did not meet the quality bar" + the metrics | disabled |
| `Ready` | 200 | "Ready — model `rf_v3`" + metrics chips | enabled |

## 8. Cross-cutting behaviour

| Concern | Behaviour |
| --- | --- |
| **Request ID** | Generated per request, echoed in `X-Request-ID` and in the body. Every log line carries it. |
| **CORS** | `ui` origin allow-listed by env var. `*` is not used, even in dev. |
| **Errors** | One envelope everywhere: `{"error": "<machine_code>", "detail": "<human string>", "request_id": "..."}`. No HTML error pages, no tracebacks over the wire. |
| **Logging** | Structured JSON to stdout. Tracebacks logged, never returned. |
| **Timeouts** | Enrichment 2 s. No timeout on training — `/status` is the mechanism for long runs. |
| **Idempotency** | `/predict` is pure. `/train` is not, and is guarded by the 409 in §5.1. |
| **Concurrency** | One training job at a time in v1, enforced by a lock plus the 409. |

## 9. Decisions

> **Decision (F-2):** Ungrounded predictions return `200`, not `422` or `409`.
> **Options considered:** `422 Unprocessable`, `409 Conflict`, a `X-Grounded: false` header.
> **Chosen because:** handout Part 4 specifies `grounded` as a *body field* on the `200`
> response shape. The request was well-formed and was successfully processed; the honest
> answer is "I don't know". A non-2xx would push consumers to `catch` it, and the whole
> point of Part 1 is that "I don't know" must be as consumable as a score.
> **Cost accepted:** a careless consumer that checks only the status code will read a
> `predicted_label` of `"uncertain"` as an outcome.
> **Would revisit if:** a downstream integration needed status-code-level routing.

> **Decision (F-3):** `complete + promoted:false` is a distinct outcome from `failed`.
> **Options considered:** collapse both into `failed`; add a fifth `rejected` state.
> **Chosen because:** the handout fixes the `/status` enum at four values, so a fifth state
> would break the contract. But "the pipeline broke" and "the pipeline worked and the model
> was weak" need different responses from the user, and only the second one is progress.
> **Cost accepted:** consumers must read `promoted`, not just `status`.
> **Would revisit if:** the enum were ours to extend.

## 10. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q10 | Should `POST /train/{job_id}/cancel` exist? Proposal: no in v1. | C | 6:00 |
| Q11 | Does `/similar` require a promoted model, or work off any built index? Proposal: require promoted, for one consistent version story. | A/C | 6:30 |
| Q12 | Poll interval — 750 ms fixed, or adaptive to `rows_total`? Proposal: fixed with backoff. | D | 6:00 |

## 11. Acceptance criteria

- [ ] All four handout Part 4 shapes match byte-for-byte on field names and types.
- [ ] Every row of the §6.6 matrix has a passing test and a recorded manual `curl`.
- [ ] `/status` never reports `complete` unless `processed + failed == received`.
- [ ] `/health` is 503 before a promoted model exists, verified on a clean clone.
- [ ] Ungrounded responses are `200` and carry `ungrounded_reason`.
- [ ] The UI blocks scoring with a stated reason when `/health` is not ok.
- [ ] A killed training thread leaves the job `failed`, never `training`.
- [ ] Every error response uses the single envelope in §8.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial app flow, pre-build |
