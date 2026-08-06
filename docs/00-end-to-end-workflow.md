# End-to-End Workflow Plan

| Field | Value |
| --- | --- |
| **Document** | `00-end-to-end-workflow.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | All of `docs/01` … `docs/06` |

---

## 1. Purpose

This is the map. It states what gets built, in what order, by whom, and what "done"
means at each boundary — from a raw CSV on disk to a trend score rendered in a browser.
Every other document in `docs/` expands one box on this map.

Read this first. Read `06-implementation-plan.md` second.

## 2. Scope

**In scope**
- The complete data → feature → model → serving → UI path.
- The two-track ML core: a graded **trending classifier** and a supporting
  **content-similarity engine** (adapted from the reference repository).
- Docker Compose orchestration, reproducibility guarantees, and honesty gates.
- The documentation and reporting workflow required by handout Parts 9–11.

**Out of scope**
- Multi-user accounts, auth, or personalisation. There is no user model in this system.
- Real-time streaming ingestion. Training is batch, invoked by `POST /train`.
- Cloud deployment, autoscaling, CI/CD beyond a lint+test GitHub Action.
- Collaborative filtering. We have no user-item interaction matrix; see §7 Decision D-3.

## 3. Definitions

| Term | Meaning |
| --- | --- |
| **Item** | One piece of content (a movie, short film, or video) with metadata. |
| **Trending** | The positive class. Defined precisely in `01-prd.md §5.1`; it is a *label definition decision*, not a given. |
| **Feature bundle** | The versioned artifact holding every fitted encoder, vectoriser and vocabulary. Serialised as `encoders_v{N}.joblib`. |
| **Grounded** | The model had enough in-distribution signal to stand behind its score. Formal rule in `02-trd.md §8`. |
| **Model version** | A monotonic integer `N` naming a triple: `model_v{N}.joblib`, `encoders_v{N}.joblib`, `metrics_v{N}.json`. |
| **Promotion** | Moving a trained version to `current` in the manifest. Only promoted versions are served. |
| **Neighbour rate** | `neighbour_trending_rate` — the out-of-fold mean label of an item's K nearest content neighbours. The bridge between the recommender and the classifier. |

## 4. The system in one picture

```mermaid
flowchart TB
    subgraph client["Browser"]
        UI["ui — static HTML + fetch<br/>submit · preview · score · similar"]
    end

    subgraph api_c["api container — FastAPI"]
        RT["Router<br/>/train /status /predict<br/>/health /metrics /similar"]
        JOB["Job runner<br/>background thread"]
        LOAD["Model loader<br/>+ readiness gate"]
    end

    subgraph fp["feature-pipeline — src/features/"]
        CLEAN["clean · validate · coerce"]
        ENC["encode<br/>categorical · temporal · text"]
        SIM["similarity index<br/>TF-IDF + NearestNeighbors"]
        ENR["enrichment client<br/>TMDB · cache · circuit breaker"]
    end

    subgraph store["model-store — ./models/"]
        ART["model_vN.joblib<br/>encoders_vN.joblib<br/>metrics_vN.json<br/>MANIFEST.json"]
    end

    DB[("SQLite app.db<br/>jobs · row_errors<br/>versions · predictions")]
    DATA[["./data — read-only<br/>source CSVs"]]

    UI -->|POST /predict| RT
    UI -->|POST /train| RT
    UI -->|GET /status poll| RT
    RT --> LOAD
    RT -->|inference path| ENC
    RT -->|neighbour lookup| SIM
    JOB --> CLEAN --> ENC --> SIM
    ENR -.optional, non-blocking.-> ENC
    DATA -->|read only| CLEAN
    JOB -->|write new version| ART
    LOAD -->|read current| ART
    JOB <--> DB
    RT <--> DB
```

## 5. The five moving parts

Mapped to handout Part 3, plus what each one is allowed to know.

| # | Part | Runs as | Owns | Explicitly must **not** |
| --- | --- | --- | --- | --- |
| 1 | `ui` | `nginx-unprivileged:alpine` container serving static files | Form, preview table, score card, metrics panel, progress bar, similar-items strip | Contain business logic, thresholds, or the model's decision rule |
| 2 | `api` | `uvicorn` in a Python 3.11-slim container, non-root | HTTP contract, request validation, job lifecycle, readiness gate | Do feature engineering inline in a request handler |
| 3 | `feature-pipeline` | Importable package inside the api image; also runnable as `python -m src.train` | Cleaning, encoding, temporal features, TF-IDF, similarity index, enrichment | Read a raw field directly into the model, or mutate `./data` |
| 4 | `model-store` | A bind-mounted volume `./models` | Versioned artifacts + manifest + metrics | Be overwritten in place. Ever. |
| 5 | `app.db` | SQLite file on a volume | Job state, honest row counts, version registry, prediction log | Hold training data or model weights |

## 6. The end-to-end flows

### 6.1 Training flow (the write path)

```mermaid
sequenceDiagram
    autonumber
    participant U as UI
    participant A as api
    participant J as Job runner
    participant P as feature-pipeline
    participant S as model-store
    participant D as app.db

    U->>A: POST /train (CSV multipart or {dataset_path})
    A->>A: validate: file present? header parses? >0 rows?
    A->>D: INSERT training_jobs (status=queued, rows_received)
    A-->>U: 202 {job_id, rows_received, status:"queued"}
    A->>J: dispatch(job_id)

    J->>D: status=training
    J->>P: load + clean rows
    loop per row
        P->>P: coerce types; on failure record row_error
        P->>D: increment rows_processed OR rows_failed
    end
    Note over J,D: complete is only reported when<br/>processed + failed == rows_received (§6.5 of handout)

    J->>P: deterministic split by hash(id + SPLIT_SALT)
    J->>P: fit encoders on TRAIN ONLY
    J->>P: build similarity index on TRAIN ONLY
    J->>P: compute out-of-fold neighbour_trending_rate
    J->>J: fit classifier (seed fixed)
    J->>J: calibrate probabilities on VALIDATION
    J->>J: select threshold on VALIDATION
    J->>J: evaluate once on TEST
    J->>S: write model_vN / encoders_vN / metrics_vN

    alt metrics clear the minimum bar
        J->>S: promote -> MANIFEST.current = N
        J->>D: model_versions(promoted=1); job status=complete
    else metrics below bar
        J->>D: job status=complete, promoted=0, reason recorded
        Note over J,S: artifact is kept for inspection<br/>but is never served
    end
```

**Non-negotiable in this flow:** encoders and the similarity index are fitted on the
train split only. Fitting a TF-IDF vocabulary or a category vocabulary on the full
dataset leaks test information into training and inflates every metric we report. This
is the single most common way an honest-looking pipeline lies.

### 6.2 Prediction flow (the read path)

```mermaid
sequenceDiagram
    autonumber
    participant U as UI
    participant A as api
    participant E as encoders (in memory)
    participant M as model (in memory)
    participant N as similarity index

    U->>A: POST /predict {title, genre, duration_minutes, upload_time, language, tags}
    A->>A: schema validation (pydantic)
    alt no promoted model loaded
        A-->>U: 200 {grounded:false, predicted_label:"unknown",<br/>ungrounded_reason:"no_model_loaded"}
    end
    A->>E: transform (never fit)
    E-->>A: feature vector + oov_report
    A->>N: K nearest train neighbours -> neighbour_trending_rate
    A->>M: predict_proba
    M-->>A: p
    A->>A: apply grounding rules (02-trd.md §8)
    A->>A: build top_features from coefficients/importances
    A-->>U: {trending_probability, predicted_label, model_version,<br/>top_features, grounded, ...}
    A->>A: async log to predictions table (never blocks the response)
```

Enrichment (TMDB) is **not** on this path by default. It runs in the training flow and
in an optional explicit `enrich=true` request that carries its own timeout. That is the
whole reason the feature pipeline is a separate component — see handout Part 3.

### 6.3 Readiness flow

`GET /health` returns `status: "ok"` only when **all** of the following hold:

1. `MANIFEST.json` exists and names a `current` version.
2. That version's model, encoder bundle and metrics file all deserialise.
3. `encoders_vN.feature_schema_version == src.features.SCHEMA_VERSION`.
4. `metrics_vN.roc_auc >= MIN_ROC_AUC` **and** `metrics_vN.pr_auc >= MIN_PR_AUC_LIFT ×
   positive_rate`.
5. A synthetic canary record scores without raising.

Anything else returns HTTP 503 with `status: "degraded"` and a machine-readable
`reason`. A started container is not a ready container.

## 7. Workflow-level decisions

> **Decision (D-1):** Train inside the `api` container on a background thread, not as a
> separate worker service.
> **Options considered:** separate `trainer` service + Redis/RQ queue; Celery; a
> one-shot `docker compose run trainer` container.
> **Chosen because:** the build window is three hours and a queue adds a broker, a
> second image and a whole class of "job vanished" failure modes for zero marks. Job
> state lives in SQLite, so it survives a request but not a container restart — which we
> handle by marking orphaned `training` jobs as `failed` on startup.
> **Cost accepted:** a long training run competes with request handling for the GIL;
> `/predict` latency degrades while training. We measure and report this rather than hide it.
> **Would revisit if:** training exceeded ~60 s on the target dataset, or we needed
> concurrent training runs.

> **Decision (D-2):** Static HTML + `fetch` for the UI, served by nginx — not Streamlit,
> despite the reference repository using it.
> **Options considered:** Streamlit (as in the reference repo), React + Vite, FastAPI-served Jinja templates.
> **Chosen because:** the handout requires `ui` and `api` to be separately runnable
> containers with the API contract of Part 4 exposed directly. Streamlit couples the UI
> to the Python process and makes `POST /predict` an internal function call, which fails
> requirement 7.1 #2 and makes the contract unverifiable by a judge with `curl`. nginx
> also keeps the UI image at ~20 MB, feeding the sub-400 MB stretch goal.
> **Cost accepted:** we hand-write DOM updates instead of getting widgets for free.
> **Would revisit if:** the UI were the graded artifact. It is worth 5 of 100 marks.

> **Decision (D-3):** Content-based similarity only. No collaborative filtering.
> **Options considered:** item-item CF, matrix factorisation, hybrid.
> **Chosen because:** collaborative filtering needs a user–item interaction matrix. Our
> datasets are item-metadata snapshots with no user dimension at all. CF here would be
> fabrication, not modelling.
> **Cost accepted:** we cannot personalise, and we inherit content-based filtering's
> over-specialisation problem (the reference repo's README names this too).
> **Would revisit if:** we obtained watch/interaction logs.

> **Decision (D-4):** Store a sparse TF-IDF matrix plus a `NearestNeighbors` index —
> **not** a dense N×N `similarity.pkl` as the reference repository does.
> **Options considered:** the reference approach (`cosine_similarity` over all pairs,
> pickled); FAISS; Annoy.
> **Chosen because:** the reference repo's `similarity.pkl` is O(N²) — at 5 000 items
> that is 200 MB of float64, and it is `.gitignore`d in the reference repo precisely
> because it cannot be committed. A brute-force cosine `NearestNeighbors` over a sparse
> matrix gives identical top-K results at a fraction of the size, keeping the serving
> image under the 400 MB stretch target. FAISS/Annoy are extra pinned dependencies for
> no gain at this scale.
> **Cost accepted:** query time is O(N·nnz) per lookup instead of an array slice.
> Measured, not assumed — see `02-trd.md §9.3`.
> **Would revisit if:** the catalogue exceeded ~10⁵ items.

## 8. Work split

Four owners. Names to be filled in at 5:00; the boundaries matter more than the names.

| Owner | Owns end-to-end | First deliverable (by 5:35) |
| --- | --- | --- |
| **A — Pipeline** | `src/features/`, cleaning, encoders, similarity index, versioning | Encoder bundle that round-trips through `joblib` |
| **B — Model** | `src/train.py`, split, calibration, threshold, `metrics.json`, reproducibility | A `metrics_v1.json` written by a real (if dummy-featured) run |
| **C — API** | `src/api/`, all six endpoints, job runner, readiness gate, hostile-input handling | All endpoints returning contract-shaped stubs |
| **D — UI + Ops** | `ui/`, `docker-compose.yml`, Dockerfiles, non-root, pinning, `REPORT.md` | `docker compose up` brings up both containers |

**Integration rule:** the contract in `02-trd.md §5` is frozen at 5:10. Anyone may build
against it immediately. Nobody changes it after 5:10 without all four agreeing out loud.

## 9. Phase gates

Full detail in `06-implementation-plan.md`. The gates, in one table:

| Gate | Clock | Passes when |
| --- | --- | --- |
| G0 Contracts frozen | 5:10 | Endpoint shapes committed; everyone can name what they own |
| G1 Skeleton | 5:35 | `docker compose up` → UI submits → API returns canned `grounded:false` |
| G2 UI real | 6:00 | Real metadata submitted and previewed in the browser |
| G3 Training real | 6:30 | Held-out metrics in `metrics_v1.json`, not hardcoded |
| G4 Honesty real | 7:00 | `/status` row counts match reality; `/health` was not-ok before training |
| G5 Prediction real | 7:20 | A real record gets a grounded score; an unseen genre gets `grounded:false` |
| G6 Hardened | 7:25 | Part 10 checklist passes; **BUILD FREEZE** |
| G7 Reported | 8:00 | `REPORT.md` committed and pushed |

**If a gate is missed, the phase is cut, not extended.** The fallback at every gate is
the previous gate's working system. This is the whole point of building the pipe first.

## 10. Risk register

| # | Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R1 | No usable negative class — the trending dataset contains only positives | High | Fatal | Label strategy in `01-prd.md §5.1` uses a positive set joined against a broader universe. Fallback: percentile label within a release cohort, documented as a proxy. |
| R2 | Target leakage from `popularity` / `views` / `vote_count` | High | Fatal to credibility | These are outcome variables and are on a hard deny-list in the feature pipeline, enforced by a unit test, not by discipline. `02-trd.md §6.4`. |
| R3 | TMDB API rate-limits or is blocked on event wifi | Medium | Low | Enrichment is off the `/predict` path, has a 2 s timeout, a circuit breaker, and an on-disk cache. Metadata-only features are the always-available fallback. |
| R4 | Metrics differ between two runs | Medium | Zero marks on 10 | Hash-based split (not shuffle), all seeds fixed, dataset fingerprint recorded, and a `make verify-repro` target that trains twice and diffs `metrics.json`. |
| R5 | Clever model at 7:40, no serving endpoint | Medium | Catastrophic | G1 dummy-first skeleton. No model work begins before G1 passes. |
| R6 | Image too large / slow build on venue wifi | Medium | Medium | Base images pulled at home (handout 2.2), `--no-cache-dir`, separate train/serve requirement files, multi-stage build. |
| R7 | Uncommitted work at 7:25 | Low | Total loss | Commit at every gate, not at the end. Timekeeper calls each gate aloud. |

## 11. Documentation and reporting workflow

```mermaid
flowchart LR
    T["_TEMPLATE.md"] --> P["01 PRD"] --> R["02 TRD"] --> F["03 App Flow"]
    R --> U["04 UI/UX Brief"]
    R --> B["05 Backend Schema"]
    P & R & F & U & B --> I["06 Implementation Plan"]
    I --> BUILD["Build (phases 0-6)"]
    BUILD --> REP["REPORT.md"]
    P -.decisions.-> REP
    R -.decisions.-> REP
```

Decision blocks written in §5 of each document are lifted verbatim into `REPORT.md §9.3`
and `§9.5`. The report is assembled, not composed from scratch at 7:30 — 30 minutes is
not enough time to *think* about your decisions, only enough to *transcribe* them.

## 12. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q1 | Are external API calls (TMDB) permitted at this event? Handout Part 2.5 says ask. | D | 5:00 |
| Q2 | Is an LLM permitted for text feature engineering? Handout Part 12 says ask. | D | 5:00 |
| Q3 | Which dataset combination is actually downloaded and on disk before 5:00? | A | Pre-event |
| Q4 | Team member names against the four owner roles in §8. | Prithiviraj | 5:00 |

## 13. Acceptance criteria for this document

- [ ] Every box in the §4 diagram maps to a directory in the built repository.
- [ ] Every gate in §9 has a named owner and a binary pass test.
- [ ] Every risk in §10 has a mitigation that is code or process, not intent.
- [ ] `01`–`06` exist and are consistent with this map.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial plan, pre-build |
