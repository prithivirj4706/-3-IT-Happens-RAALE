# Technical Requirements Document (TRD)
## Phase 1 — the ML core: similarity engine + trending classifier

| Field | Value |
| --- | --- |
| **Document** | `02-trd.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | `00-end-to-end-workflow.md`, `01-prd.md`, `05-backend-schema.md`, `06-implementation-plan.md` |
| **Reference implementation** | `entbappy/Movie-Recommender-System-Using-Machine-Learning` — what we take from it, and what we deliberately do not, is in §4.5 |

---

## 1. Purpose

How the ML core is built. Per the brief, **Phase 1 concentrates on the recommendation
(content-similarity) engine and the scoring model it feeds** — the pipeline that turns raw
item metadata into a versioned, calibrated, honestly-evaluated trend score, plus the K-nearest-neighbour
retrieval that explains it.

Serving mechanics, persistence and the HTTP surface are here only where they constrain
the ML design; their full treatment is in `03-app-flow.md` and `05-backend-schema.md`.

## 2. Scope

**In scope**
- Data contract, cleaning and validation rules.
- Deterministic splitting and the reproducibility guarantee.
- The similarity engine: text soup construction, vectorisation, index, retrieval.
- The `neighbour_trending_rate` feature and its leakage-safe (out-of-fold) construction.
- Feature schema, encoders, versioning, artifact layout.
- Classifier selection, class-imbalance handling, calibration, threshold selection.
- Evaluation protocol and the promotion gate.
- The grounding rules — when the system refuses to commit.
- Enrichment client design (TMDB), timeouts, circuit breaker, cache.

**Out of scope**
- UI implementation (`04-uiux-design-brief.md`).
- Database DDL (`05-backend-schema.md`).
- Collaborative filtering — no user-item matrix exists; `00-end-to-end-workflow.md` D-3.
- Deep learning / transformer embeddings. Considered and rejected in §7.5.

## 3. Definitions

| Term | Meaning |
| --- | --- |
| `SCHEMA_VERSION` | Integer constant in `src/features/__init__.py`. Bumped whenever the produced feature vector changes shape or meaning. |
| **Encoder bundle** | The fitted `ColumnTransformer` + vocabularies + TF-IDF + similarity index, pickled together as `encoders_v{N}.joblib`. |
| **Soup** | The concatenated text field the similarity engine vectorises. Term borrowed from the reference repository. |
| **OOF** | Out-of-fold. A value computed for a training row using only folds that exclude it. |
| **OOV** | Out-of-vocabulary. A categorical value not seen during fitting. |
| **Promotion gate** | The metric bar a trained version must clear before it is served. |
| **Abstain band** | The probability interval around the operating threshold where the model declines to commit. |

## 4. The ML core

### 4.1 Component layout

```
src/
├── features/
│   ├── __init__.py          SCHEMA_VERSION, FEATURE_DENYLIST
│   ├── schema.py            canonical column contract + column-name aliasing
│   ├── clean.py             per-row coercion, validation, error capture
│   ├── temporal.py          upload_time -> cyclical + calendar features
│   ├── text.py              soup construction, TF-IDF
│   ├── similarity.py        the recommendation engine (§4.3)
│   ├── neighbour.py         OOF neighbour_trending_rate (§4.4)
│   ├── encode.py            ColumnTransformer assembly, fit/transform
│   └── bundle.py            save/load encoder bundle, version + integrity checks
├── modeling/
│   ├── split.py             deterministic hash split (§5)
│   ├── train.py             fit -> calibrate -> threshold -> evaluate -> write
│   ├── evaluate.py          metric computation, metrics.json writer
│   └── explain.py           top_features for a single prediction
├── enrichment/
│   ├── tmdb.py              client, retry, circuit breaker
│   └── cache.py             on-disk cache keyed by (source, natural key)
└── store/
    ├── manifest.py          MANIFEST.json read/write, promotion
    └── loader.py            load current version, readiness gate (§10)
```

**Hard rule, enforced by test:** `src/api/` may not import `sklearn`. If a router module
can call `.fit()` or `.predict()` on a raw field, requirement FR-6 is violated no matter
what the code actually does.

### 4.2 The end-to-end ML flow

```mermaid
flowchart TD
    RAW[["raw CSV / JSON record"]] --> CLEAN["clean.py<br/>coerce · validate · capture row errors"]
    CLEAN -->|rejected rows| ERR[("row_errors table<br/>feeds rows_failed")]
    CLEAN --> SPLIT["split.py<br/>sha256(id + SPLIT_SALT) mod 100<br/>70 / 15 / 15"]

    SPLIT -->|TRAIN only| FIT["fit encoders<br/>categorical vocab · TF-IDF · scalers"]
    SPLIT -->|TRAIN only| SIMFIT["similarity.py<br/>build sparse index"]

    SIMFIT --> OOF["neighbour.py<br/>OOF neighbour_trending_rate<br/>5-fold, self excluded"]
    FIT --> XTR["X_train"]
    OOF --> XTR

    SPLIT -->|VAL / TEST| TRANS["transform only<br/>never fit"]
    SIMFIT -.full-train index.-> TRANS
    FIT -.fitted encoders.-> TRANS

    XTR --> MODEL["classifier<br/>LogReg baseline -> RF / XGB"]
    MODEL --> CAL["CalibratedClassifierCV<br/>on VALIDATION"]
    CAL --> THR["threshold selection<br/>on VALIDATION"]
    THR --> EVAL["evaluate once on TEST"]
    TRANS --> EVAL

    EVAL --> GATE{"clears promotion gate?"}
    GATE -->|yes| PROMOTE["write artifacts + promote in MANIFEST"]
    GATE -->|no| KEEP["write artifacts, do NOT promote<br/>/health stays not-ok"]
```

Two properties of this diagram carry most of the marks:

- **Everything fitted is fitted on TRAIN.** Encoders, TF-IDF vocabulary, similarity index,
  scalers. Fitting on the full frame is the fastest way to produce impressive metrics that
  a judge's retrain will not reproduce.
- **TEST is touched exactly once**, after the threshold is already fixed on VALIDATION.
  Selecting a threshold on the test set is threshold-shopping and inflates every reported
  number.

### 4.3 The similarity engine (Phase 1 centrepiece)

Adapted from the reference repository's content-based recommender, with two substantive
changes (§4.5).

**Soup construction** (`text.py`). Per item, concatenate normalised tokens:

```
soup(item) = " ".join([
    normalise(genre)      * W_GENRE,     # e.g. "thriller" repeated 3x
    normalise(language)   * W_LANG,      # 1x
    normalise_tags(tags)  * W_TAG,       # 2x
    title_tokens(title)   * W_TITLE,     # 1x
    duration_bucket(duration_minutes),   # "dur_short" | "dur_mid" | "dur_long" | "dur_feature"
])
```

Normalisation: lowercase, strip punctuation, collapse multiword genres and tags into
single tokens (`science fiction` → `sciencefiction`) so that TF-IDF treats them
atomically. Token repetition is how we weight fields without leaving the bag-of-words
model — the reference repo does the same thing implicitly by repeating cast/crew tokens.

**Vectorisation.**

```python
TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 1),
    min_df=2,
    sublinear_tf=True,
)
```

`min_df=2` drops hapax tokens, which are pure noise for neighbour search and are the bulk
of the vocabulary. `dtype` is left at the sklearn default (float64) rather than requested
as `float32`: sklearn's TF-IDF diagonal multiplication upcasts float32 back to float64
internally regardless (with a warning), so requesting it buys nothing but a spurious
warning on every fit.

**Index and retrieval.**

```python
NearestNeighbors(n_neighbors=K_MAX, metric="cosine", algorithm="brute")
```

Fitted on the L2-normalised sparse TRAIN matrix. Retrieval returns `(indices, distances)`;
`similarity = 1 - distance`.

**Contract.**

```python
def neighbours(item_vector, k: int) -> list[Neighbour]:
    """Neighbour = (train_row_id, title, similarity: float, label: int)."""
```

**Storage.** The bundle persists the sparse matrix (`scipy.sparse.csr_matrix`), the fitted
vectoriser, the fitted `NearestNeighbors`, and a parallel array of `(row_id, title, label)`.
For 20 000 items at 5 000 features this is single-digit MB.

### 4.4 `neighbour_trending_rate` — the bridge feature

The mechanism connecting the recommender to the graded classifier, and the most likely
place in this build for a silent leakage bug. Specified precisely for that reason.

**Definition.** For item *i*, with neighbour set N_k(i) drawn from the training split,
excluding *i* itself:

```
neighbour_trending_rate(i) = Σ_{j ∈ N_k(i)} sim(i,j) · y_j  /  Σ_{j ∈ N_k(i)} sim(i,j)
```

A similarity-weighted mean label. Emitted alongside two companions:

| Feature | Meaning |
| --- | --- |
| `neighbour_trending_rate` | weighted mean label of the K nearest train neighbours |
| `neighbour_max_similarity` | similarity to the single nearest neighbour — the OOD detector |
| `neighbour_support` | how many neighbours cleared `MIN_SIM` (default 0.10) |

**Computation differs by split, and this is the whole point:**

| Split | How the value is computed |
| --- | --- |
| **TRAIN** | 5-fold OOF. For fold *f*, build the index on train-minus-*f* and query rows in *f*. A row never sees its own label, and never sees a neighbour that shares its fold. |
| **VAL / TEST** | Index built on the full TRAIN split. These rows are not in the index, so no exclusion is needed. |
| **Inference** | Same full-TRAIN index, loaded from the bundle. |

> **Decision (T-1):** Compute the neighbour feature out-of-fold with self-exclusion.
> **Options considered:** (a) in-fold with self-exclusion only; (b) drop the feature; (c)
> use it only as a UI explanation, never as a model input.
> **Chosen because:** (a) is a textbook target-leakage generator — the classifier learns to
> read labels through neighbour identity and produces a beautiful training curve and a
> collapsed test score. (b) discards the one genuinely non-obvious signal we have. (c) is
> the safe fallback and is what we ship if the OOF implementation is not green by 6:30.
> **Cost accepted:** ~5× the index-build cost during training, and a real risk of an
> implementation bug. Mitigated by a dedicated test: shuffling the labels must drive
> `neighbour_trending_rate`'s importance to approximately zero. If it does not, we are leaking.
> **Would revisit if:** the OOF and in-fold test metrics differed by less than noise —
> which would itself be evidence the feature carries no signal.

**Leakage test (mandatory, `tests/test_no_leakage.py`):**
1. Train normally, record test ROC-AUC.
2. Shuffle `y_train` only; retrain with the identical pipeline.
3. Test ROC-AUC on the shuffled run must fall to ≈ 0.50 ± 0.05.
   Anything materially above that means information is crossing the split boundary. This
   test gates promotion; it is not advisory.

### 4.5 What we take from the reference repository — and what we change

| Aspect | Reference repo | This build | Why |
| --- | --- | --- | --- |
| Soup + bag-of-words + cosine | ✅ adopted, unchanged in spirit | ✅ | It is the right technique at this scale |
| `CountVectorizer(max_features=5000, stop_words='english')` | ✅ | **TF-IDF**, `min_df=2`, `sublinear_tf` | Down-weights ubiquitous genre tokens that otherwise dominate every neighbour list |
| Dense N×N `similarity.pkl` | ✅ | **Sparse matrix + `NearestNeighbors`** | O(N²) float64 is 200 MB+ at 5 000 items — the reference repo `.gitignore`s it for exactly this reason. Blocks the sub-400 MB stretch goal. |
| Streamlit single process | ✅ | **FastAPI + static UI, two containers** | The handout requires a `curl`-verifiable HTTP contract and separable services |
| TMDB key hard-coded in `app.py` | ✅ (present in the source) | **Environment variable only** | Handout §6.4 and Part 10; a baked-in key leaks wherever the image goes |
| Model unpickled at import, `st.stop()` on failure | ✅ | **Readiness gate + honest `/health`** | Handout requirement 7.1 #4 |
| No evaluation of any kind | ✅ (a recommender has no labels) | **Full held-out classification metrics** | Handout Part 1. This is the core difference between the two projects. |
| Artifact versioning | none | `model_vN` + `MANIFEST.json` | Handout Part 5, no partial credit |

The reference repository is a sound content-based recommender. It is not an evaluated,
reproducible, servable ML system, and it does not claim to be. We take its retrieval
technique and rebuild everything around it.

## 5. Reproducibility (handout Part 5 — no partial credit)

### 5.1 Deterministic splitting

`sklearn.model_selection.train_test_split` with `shuffle=True` is **banned** in this
codebase, even with a fixed `random_state`. It is stable only if row *order* and row
*count* are stable; append one row upstream and every assignment shifts.

```python
SPLIT_SALT = "raale3-v1"          # frozen at 5:10, never changes within the event

def assign_split(row_id: str) -> str:
    h = hashlib.sha256(f"{SPLIT_SALT}:{row_id}".encode()).hexdigest()
    b = int(h[:8], 16) % 100
    return "train" if b < 70 else "val" if b < 85 else "test"
```

Properties this buys us: independent of row order; independent of dataset size; stable
under append; identical across machines, Python builds and library versions; and
reconstructible by a judge from the salt alone.

`row_id` precedence: an explicit `id`/`video_id`/`tmdb_id` column if present, else
`sha256` of the normalised concatenation of `title|upload_time|duration_minutes`. The
choice is recorded in `metrics.json` as `id_source`.

### 5.2 Seeds

Set in one place, `src/modeling/split.py::set_all_seeds(seed)`:

```python
os.environ["PYTHONHASHSEED"] = str(seed)   # also set in the Dockerfile, pre-interpreter
random.seed(seed); np.random.seed(seed)
# every estimator receives random_state=seed explicitly
```

Default `SEED = 42`, overridable by env var, always recorded in `metrics.json`.

### 5.3 Dataset fingerprint

```python
fingerprint = sha256(
    b"|".join(sorted(canonical_row_bytes(r) for r in rows))
).hexdigest()[:16]
```

Order-independent. Written into `metrics.json`. Two runs claiming the same metrics must
show the same fingerprint, or one of them trained on different data.

### 5.4 The verification target

```makefile
verify-repro:
	python -m src.train --data data/sample.csv --out /tmp/run_a
	python -m src.train --data data/sample.csv --out /tmp/run_b
	python scripts/diff_metrics.py /tmp/run_a/metrics.json /tmp/run_b/metrics.json --tol 1e-9
```

`diff_metrics.py` exits non-zero on any numeric divergence beyond tolerance and prints the
diverging keys. This runs in CI and is run manually before the freeze.

### 5.5 Sources of nondeterminism we explicitly close

| Source | Closure |
| --- | --- |
| Python hash randomisation over `set`/`dict` iteration | `PYTHONHASHSEED` set in the Dockerfile |
| `shuffle=True` splits | banned; hash split |
| Multithreaded BLAS float reduction order | `OMP_NUM_THREADS=1`, `n_jobs=1` in training |
| XGBoost/LightGBM histogram nondeterminism | `deterministic_histogram=true`, single thread; else fall back to RF |
| Set iteration in vocabulary construction | vocabularies sorted before freezing |
| `dict` ordering in the encoder bundle | columns sorted at bundle time |
| Wall-clock in feature engineering (e.g. "days since upload") | banned — see §6.4 |

## 6. Feature specification

### 6.1 Input contract

| Field | Type | Required | Validation |
| --- | --- | --- | --- |
| `title` | string | yes | 1–500 chars after strip |
| `genre` | string \| list[string] | yes | normalised to lowercase token(s) |
| `duration_minutes` | number | yes | 0 < d ≤ 1000; outside → clip + flag |
| `upload_time` | ISO-8601 string | yes | tz-aware; naive assumed UTC and flagged |
| `language` | string | yes | ISO-639-1 preferred; free string accepted |
| `tags` | list[string] | no | default `[]`; max 100; each ≤ 100 chars |
| `description` | string | no | used only for the soup, never as a direct feature |

Column-name aliasing (`schema.py`) maps common dataset variants — `runtime` →
`duration_minutes`, `publish_time`/`release_date` → `upload_time`,
`original_language` → `language`, `genres` → `genre` — so a judge's differently-named CSV
does not fail outright. The applied mapping is logged and returned in the `/train` response.

### 6.2 Feature set v1 (the "boring" baseline — handout §6.1)

| Group | Features | Encoding |
| --- | --- | --- |
| Categorical | `genre` (multi-label), `language` | Multi-hot over top-K by train frequency + `__other__` bucket + `__missing__` bucket |
| Duration | `duration_minutes` | Clipped to [1, 600], `log1p`, standard-scaled; plus a 4-way bucket one-hot |
| Temporal | from `upload_time` | `sin/cos(hour)`, `sin/cos(day_of_week)`, `sin/cos(month)`, `is_weekend`, `is_prime_slot` (17:00–22:00 local-naive) |
| Tags | `tags` | `tag_count`, `tag_char_mean`, `has_tags` |
| Title | `title` | `title_len_chars`, `title_word_count`, `title_has_digit`, `title_upper_ratio`, `title_has_question`, `title_has_exclaim` |
| Neighbour (§4.4) | derived | `neighbour_trending_rate`, `neighbour_max_similarity`, `neighbour_support` |

Cyclical encoding for hour/day/month rather than a raw integer: hour 23 and hour 0 are
adjacent, and an integer feature tells a linear model they are 23 apart.

### 6.3 Feature set v1.1 (stretch — handout 7.2)

Horizontally stack the TF-IDF soup matrix onto the dense v1 block and refit. Shipped only
if it **measurably beats** v1 on validation PR-AUC; both versions' metrics go in the
report either way, since the handout stretch goal is precisely "shows it improves metrics
over the metadata-only baseline". A negative result, reported, is worth more than an
unmeasured claim.

### 6.4 The leakage deny-list (enforced, not advised)

```python
FEATURE_DENYLIST = frozenset({
    "views", "view_count", "likes", "dislikes", "comment_count", "comments",
    "popularity", "vote_average", "vote_count", "revenue", "trending_date",
    "trending_rank", "engagement_rate", "watch_time", "subscribers", "is_trending",
})
```

Two reasons, both fatal if ignored:

1. **They do not exist at inference time.** A brand-new upload has no view count. A model
   using one cannot serve its stated purpose regardless of its metrics.
2. **They define or nearly define the label**, especially under fallback label P-1b.

`encode.py` raises `LeakageError` if any denied column reaches the transformer, and
`tests/test_no_leakage.py` asserts it. A comment saying "don't use views" is not a control.

Also banned: any feature derived from the current wall-clock time (`days_since_upload`,
`age_in_days`). Such a feature makes the same row produce different vectors on different
days, which breaks reproducibility (§5) and silently drifts the model.

### 6.5 Unseen categories at inference

A category not in the fitted vocabulary maps to `__other__` — never to a new column and
never to a silent zero-vector. `transform()` returns an `oov_report`:

```python
{"fields_total": 2, "fields_oov": 1, "oov_fields": ["genre"], "oov_ratio": 0.5}
```

which feeds the grounding rules in §8.

## 7. Model specification

### 7.1 Baseline (must ship)

```python
LogisticRegression(
    penalty="l2", C=1.0, solver="liblinear",
    class_weight="balanced", max_iter=1000, random_state=SEED,
)
```

`liblinear` is deterministic and single-threaded. `class_weight="balanced"` is the
cheapest honest response to imbalance. Coefficients give `top_features` for free — a real
consideration when explainability is a stated product requirement (FR-7).

### 7.2 Candidate upgrade (ship only if it wins on validation)

```python
RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=5,
    class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
)
```

`n_jobs=1` costs wall-clock and buys determinism; at this dataset size that is the right
trade. XGBoost only if RF wins *and* time remains after G5, with
`deterministic_histogram=true` and `nthread=1`.

**Selection rule:** the model with the best **validation PR-AUC** is promoted. Ties break
toward the simpler model. The losing candidates' metrics still go in the report.

### 7.3 Class imbalance

| Approach | Verdict |
| --- | --- |
| `class_weight="balanced"` | **Chosen.** Zero extra dependency, no synthetic rows, no change to the data distribution |
| SMOTE / oversampling | Rejected — adds `imbalanced-learn`, invents rows that never existed, and interacts badly with the neighbour feature (synthetic points pollute the similarity index) |
| Undersampling the majority | Rejected — throws away real signal we cannot afford at this dataset size |
| Threshold tuning alone | **Also used**, in combination — see §7.4 |

> **Decision (T-2):** `class_weight="balanced"` + validation-tuned threshold. No resampling.
> **Options considered:** SMOTE, random undersampling, focal loss.
> **Chosen because:** it is one keyword argument, it does not fabricate data, and it keeps
> the similarity index built from real items only. Handout Part 9.3 asks for this decision
> by name.
> **Cost accepted:** weighting does not help as much as resampling when the positive class
> is extremely small (< 1%). We report the base rate so the reader can judge.
> **Would revisit if:** the observed positive rate came in under 1%.

### 7.4 Calibration and threshold

`trending_probability` is displayed to a human as a probability, so it must behave like
one. Raw `predict_proba` from a balanced-weighted model or a random forest does not.

```python
CalibratedClassifierCV(base_estimator=fitted_model, method="isotonic", cv="prefit")
    .fit(X_val, y_val)
```

`method="sigmoid"` if the validation split has fewer than 1 000 rows — isotonic overfits
small calibration sets.

Threshold selection, on **validation only**:
- Default: the threshold maximising F1.
- Curator mode (a config flag, not a code change): the highest-recall threshold subject to
  `precision ≥ PRECISION_FLOOR` (default 0.30), because a curator's promotion budget makes
  false positives expensive.

The chosen threshold, the rule used, and the full precision/recall curve go into
`metrics.json`. Threshold selection never touches TEST.

### 7.5 Rejected model families

> **Decision (T-3):** No transformer/sentence embeddings.
> **Options considered:** `sentence-transformers` MiniLM embeddings for title+tags,
> replacing or augmenting TF-IDF.
> **Chosen because:** it adds ~500 MB of `torch` to the serving image — the sub-400 MB
> stretch goal dies immediately — plus a model download that may not survive event wifi,
> plus GPU/CPU float nondeterminism that endangers the 10-mark reproducibility component.
> For 10 marks of model cleverness, that is a bad trade.
> **Cost accepted:** TF-IDF misses semantic similarity — "scary" and "horror" are unrelated
> tokens to us.
> **Would revisit if:** embeddings could be precomputed offline and shipped as a frozen
> lookup table, with no `torch` in the serving image.

## 8. Grounding rules — when the system refuses to commit

Handout Part 1 and Part 4 both require this. `grounded: false` is returned when **any**
condition holds, evaluated in order; the first match sets `ungrounded_reason`.

| # | Condition | `ungrounded_reason` | `predicted_label` |
| --- | --- | --- | --- |
| 1 | No promoted model loaded | `no_model_loaded` | `"unknown"` |
| 2 | `bundle.feature_schema_version != SCHEMA_VERSION` | `feature_schema_mismatch` | `"unknown"` |
| 3 | `oov_ratio > OOV_MAX` (default 0.5) | `unseen_categories` | `"uncertain"` |
| 4 | `neighbour_max_similarity < MIN_NEIGHBOUR_SIM` (default 0.10) | `out_of_distribution` | `"uncertain"` |
| 5 | `abs(p − threshold) < ABSTAIN_BAND` (default 0.05) **and** `metrics.roc_auc < 0.70` | `low_confidence_weak_model` | `"uncertain"` |
| 6 | A required field was coerced with a warning (clipped duration, naive timestamp) **and** condition 3 or 4 is borderline | `degraded_input` | `"uncertain"` |

When grounded is `false`, `trending_probability` is **still returned** — it is the model's
raw output and hiding it would be its own form of dishonesty — but the UI renders it as an
uncommitted estimate (`04-uiux-design-brief.md §6.3`) and `predicted_label` never reads
`"trending"`.

Every threshold above is an environment variable with the stated default, and all of them
are echoed in `GET /metrics` so a judge can see the operating configuration without
reading the source.

## 9. Evaluation protocol

### 9.1 Metrics reported (all on the held-out TEST split, computed once)

| Metric | Why it is here |
| --- | --- |
| **PR-AUC (average precision)** | Headline. The right summary under class imbalance |
| **ROC-AUC** | Comparable across base rates; also gates promotion |
| **Precision / Recall / F1 @ threshold** | What the operating point actually delivers |
| **Confusion matrix** | Raw counts; no hiding behind a ratio |
| **Positive base rate** | The comparison that makes accuracy meaningless |
| **Accuracy** | Reported, explicitly labelled as uninformative here |
| **Brier score** | Whether the calibrated probabilities mean anything |
| **Majority-class baseline** | Every metric above, for a predict-always-negative model |
| **Ungrounded rate** | Fraction of test rows the system declined to score |

`metrics.json` schema is in `05-backend-schema.md §7`.

### 9.2 Promotion gate

```python
promote = (
    roc_auc >= MIN_ROC_AUC                       # default 0.60
    and pr_auc >= MIN_PR_AUC_LIFT * base_rate    # default lift 1.2
    and leakage_test_passed
    and canary_prediction_ok
)
```

A version that fails the gate is written to disk and registered — inspectable, listed in
`GET /models` — but never promoted, and `/health` continues to report the previously
promoted version, or not-ok if there is none. A bad retrain cannot take down a working service.

### 9.3 Performance measurement

`scripts/bench.py`: 500 sequential `POST /predict` calls with enrichment off, after a
50-request warm-up, from inside the compose network. Reports p50/p95/p99. The method is
stated in `REPORT.md` alongside the number, per handout stretch goal 7.2 — an unqualified
latency figure is not evidence.

## 10. Model loading and readiness

```mermaid
stateDiagram-v2
    [*] --> Starting
    Starting --> NoModel: MANIFEST absent or empty
    Starting --> Loading: MANIFEST.current = N
    Loading --> Degraded: deserialise fails / schema mismatch
    Loading --> Degraded: metrics below gate
    Loading --> Ready: all checks pass
    NoModel --> Loading: /train completes and promotes
    Degraded --> Loading: /train completes and promotes
    Ready --> Loading: newer version promoted (hot swap)
    Ready --> Degraded: canary prediction raises
```

- `NoModel` and `Degraded` → `GET /health` returns **503** with `status != "ok"` and a
  machine-readable `reason`.
- The process **never crash-loops** waiting for a model. It starts, serves `/health`
  honestly, and accepts `/train`. Handout Part 11 gives 8 marks for correct
  startup/readiness ordering; a container that exits because no model exists scores zero
  on all of them.
- Hot swap is atomic: the new bundle is fully loaded and canary-tested into a local
  variable, then swapped into the module-level reference under a lock. A failed load never
  replaces a working model.

## 11. Enrichment (TMDB) — optional, never on the critical path

| Property | Value |
| --- | --- |
| Base | `https://api.themoviedb.org/3/` |
| Auth | `TMDB_API_KEY` env var. Never in source, never in a Dockerfile layer |
| Timeout | 2.0 s connect+read |
| Retries | 2, exponential backoff with jitter, on 429/5xx/timeout only |
| Circuit breaker | 5 consecutive failures → open for 60 s; all calls short-circuit to cache-or-skip |
| Cache | On-disk, keyed `(source, natural_key)`, TTL 24 h, survives restart |
| Failure behaviour | Log, set `enrichment_used: false`, continue with metadata-only features. **Never raise into the request path.** |
| Reproducibility | Enriched values are snapshotted into the cache and the cache is fingerprinted with the dataset. A retrain hitting a live API that returned different values would break §5 — so training reads cache-only unless explicitly re-fetched. |

`GET /health` reports `enrichment_api_connected` as a separate boolean. It is **not** part
of the readiness gate: enrichment being down must not make an otherwise healthy service
report not-ready.

## 12. Failure modes and required behaviour

| Input | Required behaviour |
| --- | --- |
| Empty CSV (0 bytes) | `400`, `{"error": "empty_file"}`. No job created |
| Header-only CSV | `202` with `rows_received: 0`, then job → `failed`, reason `no_data_rows` |
| CSV missing a required column | `202`, then `failed`, reason naming the missing column and listing the aliases tried |
| CSV with some malformed rows | Job proceeds; bad rows counted in `rows_failed` with reasons in `row_errors`; trains on the rest if ≥ `MIN_TRAIN_ROWS` (default 50) |
| Single class in the label column | `failed`, reason `single_class_label` — never "train" a classifier on one class |
| `/predict` missing a required field | `422`, message naming the field |
| `/predict` with unseen genre | `200`, `grounded: false`, reason `unseen_categories` |
| `/predict` before any training | `200`, `grounded: false`, reason `no_model_loaded` |
| `/predict` with `duration_minutes: -5` | `422` — a negative duration is invalid, not clippable |
| `/predict` with `upload_time: "not a date"` | `422`, message naming the expected format |
| Training thread dies | Startup reaper and a heartbeat mark the job `failed` with the true processed count. Never leave `training` forever |
| Corrupt model file on disk | `Degraded`, `/health` not-ok, previous version retained if loadable |

## 13. Dependency pinning

Two files, both fully pinned to exact versions with hashes where practical:

- `requirements-serve.txt` — `fastapi`, `uvicorn[standard]`, `pydantic`, `scikit-learn`,
  `numpy`, `scipy`, `pandas`, `joblib`, `httpx`. No `xgboost`, no plotting.
- `requirements-train.txt` — `-r requirements-serve.txt` plus training-only extras.

No `latest`, no unbounded ranges, no `>=`. Installed with `pip install --no-cache-dir`.
The serving image is built from `requirements-serve.txt` only — this is most of how the
400 MB target is met.

## 14. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q5 | K for the neighbour feature — 10, 20, or tuned on validation? | A/B | 6:30 |
| Q6 | Field weights (`W_GENRE`, `W_TAG`, …) — fixed at 3/2/1/1 or tuned? Default fixed; tuning only if G3 lands early | A | 6:30 |
| Q7 | Does v1.1 TF-IDF actually beat v1 on validation PR-AUC? Answer is empirical; both go in the report | B | 7:00 |
| Q8 | Threshold rule: F1-max or precision-floor? Depends on `01-prd.md` Q4 | B | 6:45 |
| Q9 | If TMDB is disallowed, is `enrichment_api_connected` reported `false` or `null`? Proposal: `null` with `"disabled"` | C | 5:30 |

## 15. Acceptance criteria

- [ ] `tests/test_no_leakage.py` passes: shuffled labels → test ROC-AUC ≈ 0.50 ± 0.05.
- [ ] `tests/test_denylist.py` passes: any denied column raises `LeakageError`.
- [ ] `make verify-repro` exits 0 — two runs, identical `metrics.json` numerics.
- [ ] `src/api/` contains no `sklearn` import (asserted by test).
- [ ] Every encoder is fitted on TRAIN only (asserted by a split-audit test).
- [ ] `metrics.json` carries seed, salt, split counts, dataset fingerprint, `id_source`, threshold, and the majority-class baseline.
- [ ] All six grounding rules in §8 have a test case producing the stated `ungrounded_reason`.
- [ ] All thirteen rows of §12 have a passing test.
- [ ] `/health` is not-ok on a cold start and ok only after a promoted model loads.
- [ ] Serving image < 400 MB (`docker images`).

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial TRD, Phase-1 ML core focus |
