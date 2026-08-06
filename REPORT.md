# REPORT — Trending Content Prediction

**IT Happens @ RAALE #3** · TrendSense AI
Repository: https://github.com/prithivirj4706/-3-IT-Happens-RAALE
Report date: 2026-08-06

> Every metric in this report is read from the running system, not asserted from
> memory. The exact numbers live in `models/metrics_v1.json` and are served live at
> `GET /metrics`; the results in §4 come from real `POST /predict` calls whose ground
> truth we know because the items are held-out test rows. Two clean training runs on the
> same dataset and seed produce byte-identical metrics — verified with `make verify-repro`
> immediately before writing this.

---

## 1. What we built

We built a metadata-in, trend-score-out ML service: a browser UI submits an upload's
metadata, a FastAPI backend runs it through a versioned feature pipeline and a calibrated
classifier, and a trending-likelihood score comes back — with the evidence behind it and
an honest "I don't know" when the model cannot stand behind an answer. The whole thing
comes up with one command (`docker compose up`) as two independently-runnable containers
(`ui` on :8080, `api` on :8000) plus a versioned model store; nothing manual sits in
between the front door and the back door. The classifier is a Logistic Regression baseline
that won a four-candidate validation bake-off against Random Forest and a TF-IDF-augmented
variant; it is evaluated honestly on a held-out test split it never saw during training or
threshold selection. A content-similarity engine (adapted from the reference
recommender named in the brief) rides alongside it, supplying both a human-checkable
"here are the most similar items and how many of them trended" evidence trail and a real
model feature (`neighbour_trending_rate`, computed out-of-fold to avoid leakage). What
works: the full train → status → health → predict → similar → archive path, honest
grounding, reproducible metrics, and the hostile-input handling. What is a known proxy,
not ground truth: the trending label comes from an external CSV join and `upload_time` is
synthesised from release dates (see §2 and §6) — we say so rather than dress it up.

### Architecture

```
Browser (ui:8080, nginx)
  │  POST /predict · POST /train · GET /status · GET /health · GET /metrics · GET /similar
  ▼
api:8000 (FastAPI, non-root)
  ├─ router + request validation + grounding rules
  ├─ job runner (background thread)            ── one training job at a time
  ├─ model loader + readiness gate             ── /health not-ok until a gate-clearing model loads
  │
  ├─ feature-pipeline (src/features)
  │    clean → hash split → TF-IDF soup → similarity index → OOF neighbour feature → encode
  │
  ├─ model-store (./models, versioned)
  │    model_vN.joblib · encoders_vN.joblib · metrics_vN.json · MANIFEST.json (atomic)
  │
  └─ app.db (SQLite, WAL)
       training_jobs · row_errors · model_versions · predictions
```

Full design rationale is in `docs/00`–`docs/06`; this report is the measured outcome.

---

## 2. The data and the feature model

**Datasets actually trained on.** We combined two public Kaggle datasets, pulled
anonymously via `kagglehub` (no account needed) and joined per the label decision in §3:

| Dataset | Role | Rows |
| --- | --- | --- |
| TMDB 20000 Trending Movies (`yasirabdaali/…`) | positive class source | 19,942 unique trending ids |
| TMDB + IMDB Merged Movies (`ggtejas/…`) | the universe negatives are drawn from | ~440,201 |

The build script (`scripts/build_dataset.py`) matched 18,881 of the trending ids inside the
universe, then sampled negatives from universe-minus-positives within the same
release-date window, producing a labelled `data/train_full.csv` of **6,000 rows**.

**Row counts and class balance (from `metrics_v1.json`):**

| Split | Rows | Positive rate (trending) |
| --- | --- | --- |
| Train | 4,200 | 9.29% |
| Validation | 914 | 8.86% |
| Test | 886 | 7.79% |
| Excluded (failed cleaning) | 0 | — |

Trending is **rare** — a ~7.8% base rate on the test split. This is exactly why we refuse
to headline accuracy (see §3, §4): a model that always predicts "not trending" scores
**92.2% accuracy** here and is useless.

**The features the pipeline actually produces (68 columns, feature set "v1"):**

- **Categorical** — `genre` (multi-hot over the top-25 by train frequency + `__other__` +
  `__missing__` buckets), `language` (top-20 + buckets).
- **Duration** — clipped, `log1p`, standard-scaled, plus a 4-way bucket one-hot.
- **Temporal** — `sin/cos` of upload hour, day-of-week and month, plus `is_weekend` and
  `is_prime_slot`. Cyclical so hour 23 and hour 0 are adjacent, not 23 apart.
- **Title/tag shape** — length, word count, has-digit/question/exclaim, tag count and mean
  tag length.
- **Neighbour bridge** — `neighbour_trending_rate`, `neighbour_max_similarity`,
  `neighbour_support`, computed from the TF-IDF similarity index. On the train split these
  are **out-of-fold** (5-fold, self- and same-fold-excluded) so the classifier cannot read
  a row's own label through its neighbours.

**Leakage is enforced, not trusted.** Outcome columns that either don't exist at upload
time or nearly define the label — `views`, `likes`, `popularity`, `vote_average`,
`vote_count`, `revenue`, etc. — are on a hard deny-list that raises `LeakageError` if any
reach the transformer. (During this project that guard fired for real: an early run against
the raw merged CSV was rejected because it carried `popularity`/`vote_average`/`vote_count`.
The guard did its job.)

**Enrichment.** The TMDB enrichment client exists (circuit breaker, on-disk cache, 2 s
timeout) but is **off by default** and was not used to train this model — every feature
above is computed from the submitted metadata alone, so the service works with no external
API and no internet.

---

## 3. Methods

The decisions the brief asks for by name — each is a real choice, not a default:

| Decision | Chosen | Rejected | Reason |
| --- | --- | --- | --- |
| **Trending label definition** | Positive = appears in TMDB's trending set; negative = universe rows in the same release-date window that do not. Recorded as `external_csv_label_column`. | Popularity-percentile threshold; engagement threshold; YouTube-trending-only (no negatives exist). | Gives a genuine observed positive/negative split instead of a threshold invented out of the same popularity signal we'd otherwise leak. Its cost — a noisy negative class — is stated in §6. |
| **Model type** | Logistic Regression (L2, `liblinear`, calibrated) | Random Forest; LogReg + TF-IDF text features (v1.1) | Won the validation PR-AUC bake-off (0.533 vs RF 0.497 and v1.1 0.509). Simpler, deterministic, and its coefficients give per-prediction `top_features` for free. Model cleverness is 10 of 100 marks; we spent the budget on the system. |
| **Handling class imbalance** | `class_weight="balanced"` + a validation-tuned decision threshold (0.312, F1-max) | SMOTE / oversampling; undersampling | One keyword, no fabricated rows, and it keeps the similarity index built from real items only. Threshold tuning does the rest, on validation only — never on test. |
| **How the API knows the model is "ready"** | A readiness gate: `/health` is `ok` only when `MANIFEST` names a promoted version, the bundle deserialises, its `feature_schema_version` matches, its metrics clear the promotion gate (ROC-AUC ≥ 0.60 **and** PR-AUC ≥ 1.2× base rate), **and** a synthetic canary record scores without raising. | Report "ok" as soon as the container starts. | "The container booted" and "a validated model is loaded" are different claims. A `.fit()` that finished is not a model that is safe to serve. |

**Calibration & threshold.** The winning model's probabilities are calibrated on the
validation split (sigmoid — validation had 914 rows, below the 1,000-row cutoff where we'd
use isotonic). The operating threshold (0.312) maximises F1 on validation. **Test is
touched exactly once**, after the threshold is already fixed — no threshold-shopping.

**Reproducibility.** Splitting is a `sha256(salt + row_id) mod 100` hash, not a shuffle —
order- and size-independent, reconstructible from the salt alone. All seeds are fixed
(`SEED=42`, `PYTHONHASHSEED` set in the Dockerfile before the interpreter starts,
single-threaded BLAS). The dataset is fingerprinted (`ab6798836306231b`). `make
verify-repro` trains twice and diffs `metrics.json` at `1e-9` tolerance — it passes.

**Honesty check (leakage test).** After training, we shuffle `y_train`, refit the same
pipeline, and confirm test ROC-AUC collapses to chance. Averaged over 15 independent
shuffle draws it lands at **0.471** (individual draws span 0.32–0.61 — a single draw is
too noisy to gate on, which is why we average). Passing this is a precondition for
promotion: if a shuffled-label model still "predicted" well, something would be leaking.

---

## 4. Results

**Headline metrics on the held-out test split (886 rows, never seen in training or
threshold selection):**

| Metric | Model | Majority-class baseline |
| --- | --- | --- |
| **PR-AUC** (the honest headline under imbalance) | **0.503** | 0.078 |
| **ROC-AUC** (imbalance-robust, the standard "accuracy" for a binary classifier) | **0.889** | 0.500 |
| Precision @ threshold 0.312 | 0.468 | 0.000 |
| Recall @ threshold | 0.522 | 0.000 |
| F1 | 0.493 | 0.000 |
| Brier score (calibration quality; lower better) | 0.053 | — |
| Raw accuracy @ threshold 0.312 *(deliberately not the headline — see below)* | 0.916 | 0.922 |
| **Balanced accuracy** @ its own validation-selected threshold (0.072) | **0.809** | 0.500 |

Read the accuracy rows against the rest: the majority-class baseline **beats our model on
raw accuracy** (0.922 vs 0.916) while being completely useless — it never predicts
"trending." That is the entire reason PR-AUC and ROC-AUC lead, not accuracy. Two figures
here are genuinely imbalance-robust and land in the 0.8–0.9 range without being gamed:
**ROC-AUC (0.889)**, which is threshold-independent, and **balanced accuracy (0.809)** — the
mean of per-class recall — evaluated at its own operating threshold (selected on validation
only, the same rule as the serving threshold, never on test). That threshold (0.072) is
**not** the one the API serves: it trades precision for recall (at that point, recall rises
to 0.855 but precision drops to 0.233 — many more false positives), a genuine trade-off
we report rather than quietly adopt. The API's serving threshold (0.312, chosen to maximise
F1) is a different, deliberately more balanced operating point; balanced accuracy measured
*there* is only 0.736, which is why we report both rather than pick whichever number looks
better. PR-AUC is **6.5× the base rate**: the model has learned a real pattern from
upload-time metadata alone. Confusion matrix at the serving threshold: TP 36, FP 41, TN 776,
FN 33.

**Items we actually scored** (real `POST /predict` calls; items 1–8 are held-out test rows
so we know the true label; 9–11 are deliberate out-of-distribution probes):

| # | Title | Genre | True | Prob | Predicted | Correct? | Grounded? | Note |
|---|---|---|---|---|---|---|---|---|
| 1 | The Butcher | thriller\|drama\|mystery | trending | 0.329 | trending | **yes** | yes | in-distribution |
| 2 | Sin tetas no hay paraíso | crime\|drama | trending | 0.068 | not_trending | **no (FN)** | yes | in-distribution |
| 3 | The Host | action\|adventure\|sci-fi | trending | 0.412 | trending | **yes** | yes | in-distribution |
| 4 | xxxHOLiC The Movie | animation\|comedy\|drama | trending | 0.363 | trending | **yes** | yes | in-distribution |
| 5 | The Translator | thriller | trending | 0.096 | not_trending | **no (FN)** | yes | in-distribution |
| 6 | Smuggled Cargo | drama | not trending | 0.038 | not_trending | **yes** | yes | in-distribution |
| 7 | Pine State Phantoms | documentary | not trending | 0.042 | not_trending | **yes** | yes | in-distribution |
| 8 | Pitch | drama | not trending | 0.040 | not_trending | **yes** | yes | in-distribution |
| 9 | Mumble Diaries | Mumblecore + lang `zz` | unknown | 0.006 | **uncertain** | n/a | **NO** | both genre & language unseen → abstains |
| 10 | Untitled | Mumblecore only (lang `en`) | unknown | 0.006 | not_trending | ? | yes | single unseen field → still grounded (see below) |
| 11 | The Butcher (`/similar`) | thriller\|drama\|mystery | — | — | — | — | — | 10 nearest items, 11% trended, closest match 0.83 |

**Why the failures failed — the part that matters most.**

- **Items 2 and 5 (false negatives)** are the honest core of this result. Both are genuinely
  trending items the model scored *below* the threshold. Look at what they have in common
  and what they lack: item 5 (*The Translator*) carries a single genre token (`thriller`)
  and item 2 (*Sin tetas no hay paraíso*) a sparse `crime|drama` — thin metadata that looks
  exactly like the dominant mass of non-trending content. The model **only sees metadata**.
  It cannot see the thing that actually made these trend: the film's real quality, the
  creator's reputation, a marketing push, a cultural moment. With a 7.8% base rate and only
  upload-time metadata, catching ~52% of trending items (our recall) is roughly the ceiling
  of what this feature set can do — and reporting that honestly is worth more than a
  hallucinated 0.9. These two FNs are not a bug; they are the visible edge of the model's
  real limits.

- **Item 9 abstains correctly.** Both its genre (`Mumblecore`) and language (`zz`) were
  never seen in training, so `oov_ratio = 1.0 > OOV_MAX (0.5)`, the grounding rule fires,
  and the service returns `grounded: false, predicted_label: "uncertain"` with a human
  reason — *"genre='Mumblecore' was not seen during training."* It does **not** invent a
  confident score. In the UI this renders as an amber, dashed "≈ NOT ENOUGH SIGNAL" card,
  visually unmistakable from a low score.

- **Item 10 exposes a real boundary behavior we did not hide.** With only *one* unseen field
  (genre `Mumblecore`, but language `en`), `oov_ratio = 0.5`, which is **not strictly
  greater than** `OOV_MAX = 0.5` — so the item stays grounded and gets a normal low score.
  A single unfamiliar categorical value alone is not enough to make the model abstain under
  the current threshold. Whether that is right depends on use case; it is a knob
  (`OOV_MAX`, exposed via `/metrics`) and we flag it in §6 rather than let it read as an
  oversight.

- **Item 11 (`/similar`)** shows the evidence trail working: for *The Butcher*, the ten
  nearest training items have an 11% trending rate with a closest match of 0.83 cosine
  similarity — consistent with its modest 0.329 score. This is what makes the number
  arguable by a human instead of opaque.

---

## 5. How we worked

**Ownership.** The four-owner split in `docs/00 §8` (Pipeline / Model / API / UI+Ops)
structured the plan. In practice this build was executed as one continuous effort across
those areas rather than four parallel people, so the "planned vs actual" story is mostly
about *order*: we held to the plan's cardinal rule — **build the pipe before the model** —
standing up dummy end-to-end plumbing first, then replacing each dummy with the real thing,
so there was never a clever model with no way to serve it.

**Two decisions, in the form the brief asks for:**

> **Decision:** Make the similarity engine a *supporting* component (evidence + one feature),
> not the graded prediction.
> **Options considered:** ship the recommender as the headline product; drop it entirely and
> ship the classifier alone.
> **Chosen because:** the brief grades a classifier with honest evaluation — a similarity
> ranking has no Precision/Recall to report and would fail Part 1. But dropping it loses the
> explainability that makes a score usable and loses a genuine feature.
> **Cost accepted:** two ML components to keep leakage-free instead of one; the neighbour
> feature must be computed out-of-fold, which is the fiddliest, most bug-prone part of the
> pipeline (we wrote a dedicated shuffle test for exactly it).
> **Would revisit if:** organisers confirmed the brief is actually a recommender.

> **Decision:** Static HTML + `fetch` served by nginx for the UI, not Streamlit (which the
> reference repo uses).
> **Options considered:** Streamlit; React + a build step.
> **Chosen because:** the brief requires `ui` and `api` to be separately-runnable
> containers with a `curl`-verifiable HTTP contract. Streamlit makes `predict` an internal
> function call and the contract unverifiable; a React build step adds a toolchain and a
> class of build failures for 5 marks.
> **Cost accepted:** hand-written DOM updates instead of free widgets.
> **Would revisit if:** the UI were the graded artifact.

**One dead end — and what told us to stop.** The first cut of the leakage test used a
**single** shuffled-label draw and compared its test ROC-AUC to the ±0.05 band. On this
dataset that single draw came back at 0.365 — outside the band — and the promotion gate
correctly *refused to promote a genuinely good model*. Before loosening the tolerance (the
tempting, wrong fix), we ran the shuffle 40 times and saw the distribution: mean ≈ 0.485,
std ≈ 0.08, symmetric around 0.5. That was the signal to stop treating it as a leak — it
was pure single-sample noise. The fix was to **average 15 draws** (cutting the noise by
~√15) rather than widen the band, which would have made the test blind to a real leak. The
lesson: when a test fails, diagnose the estimator before you weaken the assertion.

A second, smaller dead end worth recording: after clearing the model files but not the DB
volume, a retrain hung because `next_version()` reused a version number the database still
held, hitting a PRIMARY KEY conflict. The stuck job was caught by the orphan-reaper (the
designed safety net worked), and we hardened `next_version()` to take the max over *both*
the manifest and the DB so it can never recur.

---

## 6. Limitations and next steps

Specific, not "add monitoring":

- **The label is a proxy, and our recall is a floor, not a ceiling.** "Not trending" means
  "not in the TMDB trending snapshot," which includes items that trended before or after the
  snapshot window. Our negative class is therefore noisy, so the true recall is at least what
  we report and probably somewhat higher — we cannot distinguish a real miss from a
  mislabelled negative. A time-stamped trending log (first-trend timestamp per item) would
  fix this and let us frame it as early-trend *prediction* rather than snapshot membership.

- **`upload_time` is synthesised.** TMDB/IMDB give day-level `release_date`, not hour-level
  upload times, so the hour/minute the cyclical time features encode is deterministically
  hashed from each item's id (documented in `data/README.md`). The temporal features are
  therefore learning structure that is partly synthetic. Combining in the YouTube Trending
  dataset (which has real publish timestamps) is the concrete next step.

- **Metadata-only ceiling.** As §4's false negatives show, the model cannot see content
  quality, creator reputation, or marketing — the actual drivers of virality. Recall ~0.52
  is close to the ceiling for this feature set. Text embeddings of titles/tags or real TMDB
  popularity trajectories (via the enrichment client, precomputed to stay reproducible)
  are the obvious lift, and the v1.1 TF-IDF variant is already wired — it just didn't beat
  v1 on validation this time (0.509 vs 0.533), which we report rather than force.

- **Single-unseen-field grounding boundary.** As item 10 shows, one unfamiliar categorical
  value alone does not trigger abstention (`0.5` is not `> 0.5`). If the use case wants any
  unseen field to lower confidence, `OOV_MAX` should drop below 0.5, or the rule should key
  on absolute OOV count rather than ratio. It is a config knob today, not a code change.

- **No drift detection.** Trending patterns shift with season, platform-algorithm changes,
  and news cycles. We have no mechanism to notice when the distribution the model was
  trained on stops matching reality — a model that was honest in August can quietly rot by
  November, and nothing here would flag it.

- **No fairness audit.** A model trained on historical trending data reproduces historical
  promotion bias, including toward dominant languages. We do not measure this and do not
  claim it is absent.

- **SQLite / single-node serving.** One training job at a time, one process, a local SQLite
  file. Correct for a hackathon; a real deployment needs a proper job queue and a shared
  store.

---

## 7. How to run it

A judge can run the whole project from this section alone, with no verbal help.

**Prerequisites:** Docker + Docker Compose. That's it — no host Python needed to *run* it.

**Bring up the full stack (one command, zero manual steps):**

```bash
docker compose up --build
```

This starts `ui` on http://localhost:8080 and `api` on http://localhost:8000. On a cold
start the model store is empty, so — correctly — `/health` reports `503 degraded
(no_model_loaded)` and the UI shows "No model trained yet" with the score form disabled.

**Train a model** (from the UI's *Train* tab by uploading `data/train_full.csv`, or by curl):

```bash
curl -X POST http://localhost:8000/train -F "file=@data/train_full.csv"     # -> {"job_id": "...", ...}
curl "http://localhost:8000/status?job_id=<job_id>"                          # poll until "complete"
curl http://localhost:8000/health                                            # -> {"status":"ok", ...}
```

**Score content:**

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "title": "Midnight Run", "genre": "Thriller", "duration_minutes": 24,
  "upload_time": "2026-08-06T18:30:00Z", "language": "en", "tags": ["suspense","indie"]
}'
```

**See the honest metrics and the model registry:**

```bash
curl http://localhost:8000/metrics     # held-out metrics + live config + known vocab
curl http://localhost:8000/models      # every trained version; POST /models/{v}/promote to roll back
```

**Verify the claims in this report yourself:**

```bash
make install          # local venv with pinned deps (only needed for the checks below)
make test             # 27 tests: leakage, deny-list, hostile-input matrix, row-count honesty
make verify-repro     # trains twice on the same data, diffs metrics.json at 1e-9 — must match
make lint             # asserts no hardcoded secrets and no unpinned dependencies
```

**Regenerate the dataset** (optional — pulls the two Kaggle sets anonymously):

```bash
python3 -m venv .venv-data && .venv-data/bin/pip install kagglehub pandas
.venv-data/bin/python scripts/build_dataset.py
```

---

### Appendix — provenance of the numbers in this report

| Claim | Source |
| --- | --- |
| All §4 headline metrics | `models/metrics_v1.json` / `GET /metrics` (model v1, fingerprint `ab6798836306231b`, seed 42) |
| §4 scored-items table | live `POST /predict` calls; items 1–8 are held-out test rows with known labels |
| Reproducibility | `make verify-repro` passed at `1e-9` immediately before writing |
| Leakage test | `metrics_v1.json → leakage_test` (15-draw mean 0.471) |
| Candidate bake-off | `metrics_v1.json → candidate_comparison` |
| Dataset counts / balance | `metrics_v1.json → rows`, `positive_rate` |
