# IT Happens @ RAALE #3 — Trending Content Prediction

A metadata-in, trend-score-out ML service: a versioned, honestly-evaluated classifier that
predicts whether newly uploaded content is likely to trend, backed by a content-similarity
engine (adapted from
[entbappy/Movie-Recommender-System-Using-Machine-Learning](https://github.com/entbappy/Movie-Recommender-System-Using-Machine-Learning))
that supplies both a human-checkable evidence trail and a real model feature.

**Status: full stack built and tested — backend + UI.** `docker compose up` brings up both
the FastAPI `api` (all six contract endpoints, feature pipeline, similarity engine,
classifier) and the `ui` (a static TrendSense-styled front end). See
[`docs/06-implementation-plan.md`](docs/06-implementation-plan.md) for phase status.

## Read in this order

| # | Document | Answers |
| --- | --- | --- |
| 0 | [`docs/00-end-to-end-workflow.md`](docs/00-end-to-end-workflow.md) | What are we building, in what order, and why — the map. |
| 1 | [`docs/01-prd.md`](docs/01-prd.md) | What the product does, for whom, and the label/honesty decisions that define it. |
| 2 | [`docs/02-trd.md`](docs/02-trd.md) | How the ML core works — Phase 1 focus: the similarity engine and the trending classifier. |
| 3 | [`docs/03-app-flow.md`](docs/03-app-flow.md) | Every request path through the system, contracts, state machines, hostile inputs. |
| 4 | [`docs/04-uiux-design-brief.md`](docs/04-uiux-design-brief.md) | Screens, components, the honesty-first design of the score card. |
| 5 | [`docs/05-backend-schema.md`](docs/05-backend-schema.md) | SQLite DDL, artifact layout, `metrics.json` / `MANIFEST.json` shapes, config. |
| 6 | [`docs/06-implementation-plan.md`](docs/06-implementation-plan.md) | The phase-by-phase build sequence, exit tests, and fallbacks. |

Each document uses the shared template at [`docs/_TEMPLATE.md`](docs/_TEMPLATE.md).

## Source brief

Built against the *IT Happens @ RAALE #3 — Trending Content Prediction* student handout
(`docs/reference/handout.pdf`) and the reference implementation named in the brief,
cloned for study at `docs/reference/` notes in `02-trd.md §4.5`.

## Running the backend

```bash
docker compose up --build
```

Brings up the `ui` on `http://localhost:8080` and `api` on `http://localhost:8000` — one
command, zero manual steps. Open the UI in a browser, or drive the API directly with
`curl`. Cold start serves `/health` as `503 {"status":"degraded","reason":"no_model_loaded"}`
until a model is trained (`docs/03-app-flow.md §6.1`), and the UI reflects that honestly
(the score form is disabled with a reason until a model exists).

The front end is styled from the supplied Stitch **TrendSense AI** design set
(`docs/reference/stitch_design/`) — deep-navy studio aesthetic, glassmorphism cards, indigo
accents — applied to the real, honesty-preserving screens: an ungrounded prediction renders
as an amber, dashed "not enough signal" card, never as a confident low score.

```bash
curl -X POST http://localhost:8000/train -F "file=@data/train_full.csv"   # -> job_id
curl "http://localhost:8000/status?job_id=<id>"                            # poll until complete
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "title":"Midnight Run","genre":"Thriller","duration_minutes":24,
  "upload_time":"2026-08-06T18:30:00Z","language":"en","tags":["suspense","indie"]
}'
```

### Local development (no Docker)

```bash
make install         # creates .venv, installs pinned deps
make test             # 27 tests: leakage, denylist, hostile-input matrix, row-count honesty
make verify-repro     # trains twice against a committed fixture, diffs metrics.json
make run              # uvicorn on :8000
```

Dataset build (`scripts/build_dataset.py`) pulls two Kaggle datasets via `kagglehub`
(anonymous, no login) and joins them per `docs/01-prd.md` Decision P-1 — see
[`data/README.md`](data/README.md) for provenance and a known limitation
(`upload_time` is a synthesised proxy, not observed data).

### What's built vs. pending

| Component | Status |
| --- | --- |
| Feature pipeline (clean, encode, temporal, text, similarity, neighbour) | ✅ `src/features/` |
| Classifier training (4-candidate search, calibration, threshold, leakage test, promotion gate) | ✅ `src/modeling/` |
| SQLite job/version/prediction store, atomic `MANIFEST.json` | ✅ `src/store/` |
| All six API endpoints (`/train /status /health /predict /similar /metrics` + `/models`) | ✅ `src/api/` |
| TMDB enrichment client (circuit breaker, cache, off by default) | ✅ `src/enrichment/` |
| Dockerfiles (api non-root + pinned + healthcheck; ui nginx-unprivileged) + `docker-compose.yml` | ✅ |
| `ui/` — TrendSense-styled static front end (dashboard, simulator, evidence, archive, train) | ✅ |
| `REPORT.md` | ⏳ Phase 7, written after a real judged run |

**Known trade-off:** the serving image is ~700MB, over the 400MB stretch target
(`docs/02-trd.md §13`) — scipy+pandas+scikit-learn+numpy alone account for ~336MB and are
not optional for this architecture (see `docs/00-end-to-end-workflow.md` Decision D-4 on
why a dense-only similarity engine was rejected). Logged here rather than silently missed.
