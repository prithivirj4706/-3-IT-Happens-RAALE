# Product Requirements Document (PRD)

| Field | Value |
| --- | --- |
| **Document** | `01-prd.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | `00-end-to-end-workflow.md`, `02-trd.md`, `03-app-flow.md`, `04-uiux-design-brief.md` |

---

## 1. Purpose

Somebody at a platform has to decide what to promote. Today that decision is a person
scanning a list of new uploads and guessing. This product replaces the guess with a
scored, evaluated, checkable prediction — and, critically, tells the user when it does
not know.

This document defines **what** we are building and **why it is good enough**. It does not
define how; that is `02-trd.md`.

## 2. Scope

**In scope (v1, the hackathon build)**
- Submit one item's metadata → receive a trending-likelihood score with supporting evidence.
- Upload a labelled CSV → train a versioned classifier → see honest held-out metrics.
- See how far along a training run is, with real row counts including failures.
- See content most similar to the submitted item, and how much of it trended.
- A running service another team can start with one command.

**Out of scope (v1)**
- User accounts, authentication, roles, personalisation.
- Recommending content *to a viewer*. This system scores content, not people.
- Multi-tenant model isolation, A/B serving, shadow deployments.
- Automated retraining schedules or drift detection. Named as a limitation in `REPORT.md §9.6`.
- Any claim about *why* content trends. We model correlation between upload-time metadata
  and a historical trending label. That is not causation and the UI must not imply it is.

## 3. Definitions

| Term | Meaning |
| --- | --- |
| **Item** | One piece of content plus its metadata, as submitted or as a CSV row. |
| **Trending** | The positive class. Defined in §5.1 — a decision we make, not a property we observe. |
| **Trend score** | `trending_probability` ∈ [0, 1]. A calibrated probability, not a rank. |
| **Grounded** | The system had enough in-distribution signal to stand behind the score. |
| **Ungrounded** | The system declines to commit. Not an error; a valid, useful answer. |
| **Promotion budget** | The real-world cost of acting on a prediction. The reason a wrong confident answer is worse than an honest "I don't know". |

## 4. Users and jobs to be done

| User | Job to be done | Success looks like |
| --- | --- | --- |
| **Platform curator** | "I have 200 new uploads this morning. Which 10 do I put on the homepage?" | A ranked score per item, and a clear signal on which scores not to trust. |
| **Independent creator** | "I'm about to publish. Does the metadata I chose help or hurt me?" | A score plus which of *their* attributes moved it — genre, upload hour, tag count. |
| **ML/platform engineer (us)** | "Did this model actually learn anything?" | Held-out Precision/Recall/F1/ROC-AUC/PR-AUC, reproducible across runs. |
| **Judge / evaluator** | "Can I verify this claim without the team in the room?" | `curl` against the Part 4 contract, a retrain producing identical metrics, a report that matches. |

**Primary user for v1 is the platform curator.** When a design choice trades off between
curator and creator, curator wins.

## 5. The product decisions that define the product

### 5.1 What counts as "trending" — the label definition

This is the single most consequential product decision in the build. Everything
downstream is measured against it, and the handout's report table (Part 9.3) asks for it
by name.

> **Decision (P-1):** Trending = the item appears in a curated trending set, where the
> negative class comes from a broader catalogue of items that did **not** appear.
> Concretely: positives from *TMDB 20000 Trending Movies*; the universe from
> *TMDB + IMDB Merged Movies* (~400 K); join on TMDB id; negatives are universe minus positives,
> restricted to the same release-date window as the positives.
> **Options considered:**
> (a) *Popularity percentile* — trending = `popularity ≥ P90` within a release-month cohort.
> (b) *YouTube trending dataset alone* — every row is a trending video, so no negatives exist.
> (c) *Engagement threshold* — trending = `views > X`.
> **Chosen because:** it produces a genuine, observed positive/negative distinction rather
> than a threshold we invented. Option (b) has no negative class at all — a model trained
> on it can only learn "yes". Options (a) and (c) define the label out of the same
> popularity signal we would otherwise want as a feature, which makes leakage almost
> unavoidable and makes the metric meaningless.
> **Cost accepted:** the negative class is "not in TMDB's trending snapshot", which
> includes items that trended *before* or *after* the snapshot window. Our labels are
> therefore noisy, and our reported recall is a floor, not a ceiling. We state this in the
> report rather than hiding it.
> **Would revisit if:** we obtained a time-series trending log with per-item first-trend
> timestamps.
>
> **Fallback (P-1b), if the merged dataset is not on disk at 5:00:** use the percentile
> label (option a) within release-month cohorts, and *hard-exclude* `popularity`,
> `vote_average`, `vote_count`, `revenue`, `views`, `likes` from the feature set. Label the
> results in the UI and report as `label_definition: "percentile_proxy"` so no reader
> mistakes it for an observed label.

### 5.2 The honesty requirement

Handout Part 1 is worth 10 marks directly and underwrites another 18 in the report.
Product-level rules, binding on the UI and the API equally:

1. **A score is never shown without its model version and its evaluation metrics.**
   The metrics panel is not a nice-to-have; it ships with the score or the score does not ship.
2. **`grounded: false` is a first-class outcome.** It renders differently — not as an
   error state and not as a low score. "I don't know" and "probably won't trend" are
   different answers and must never look the same.
3. **Accuracy is not displayed as the headline metric.** Trending content is rare; a
   majority-class predictor scores ~95% accuracy and is useless. The headline is
   **Precision / Recall / F1 / PR-AUC**, with the positive-class base rate shown beside
   them for comparison.
4. **No model, no score.** Before a promoted model exists, `/predict` returns
   `grounded: false` with `reason: "no_model_loaded"` and the UI says so in words.
5. **Metrics shown are always held-out test metrics**, never training metrics, and are
   labelled as such on screen.

### 5.3 The similarity engine — why it is in the product

Adapted from the reference repository
(`entbappy/Movie-Recommender-System-Using-Machine-Learning`), which builds a content-based
recommender over a "tag soup" of genre, keywords, cast and overview, then ranks by cosine
similarity.

It earns its place in this product for three reasons:

1. **Evidence for the curator.** "This scored 0.71" is unpersuasive. "This scored 0.71,
   and 7 of its 10 nearest content neighbours trended, here they are" is checkable by a
   human in five seconds. It converts an opaque probability into something a curator can
   argue with.
2. **A feature for the classifier.** `neighbour_trending_rate` — the out-of-fold mean
   label of the K nearest train-split neighbours — is a genuine signal that metadata-only
   features do not capture, and it is cheap. See `02-trd.md §6.3`.
3. **A grounding signal.** If an item's nearest neighbour is far away in cosine distance,
   the item is out of distribution and the score should be ungrounded regardless of what
   the classifier outputs. See `02-trd.md §8`.

> **Decision (P-2):** The similarity engine is supporting evidence and a feature source.
> It is **not** the graded prediction.
> **Options considered:** ship the recommender as the headline product; ship the
> classifier alone with no similarity view.
> **Chosen because:** the handout grades a classification model with honest evaluation
> (Part 11: reproducibility 10, model honesty 10, API correctness 10). A similarity
> ranking has no Precision/Recall to report and would fail Part 1 outright. Dropping it
> entirely, though, loses the explainability that makes the score usable and loses a real
> feature.
> **Cost accepted:** two ML components to build and keep leakage-free instead of one. The
> neighbour feature must be computed out-of-fold, which is fiddly and is the most likely
> place for a subtle bug.
> **Would revisit if:** organisers confirmed the brief is a recommender, in which case the
> classifier becomes the supporting component and metrics become ranking metrics
> (Precision@K, NDCG@K).

## 6. Functional requirements

`M` = must (this is the pass), `S` = should (stretch marks), `C` = could.

### 6.1 Prediction

| ID | Priority | Requirement | Verified by |
| --- | --- | --- | --- |
| FR-1 | M | Accept `title`, `genre`, `duration_minutes`, `upload_time`, `language`, `tags` and return the exact response shape of handout Part 4. | Contract test against a literal fixture |
| FR-2 | M | Every response carries `model_version` and `grounded`. | Schema assertion on every response |
| FR-3 | M | An input the model cannot confidently score returns `grounded: false` and a `predicted_label` that says so — never a fabricated confident score. | Unseen-genre test case |
| FR-4 | M | A prediction requested before any model is trained returns a clean, contract-shaped ungrounded response — not a 500 and not a stack trace. | Cold-start test |
| FR-5 | M | A request missing a required field returns 422 with a message naming the field. | Hostile-input suite |
| FR-6 | M | Raw metadata reaches the model only through the versioned feature pipeline. | Architecture test: no `sklearn` import in the router module |
| FR-7 | S | Return `top_features` — the three attributes that most moved this specific score. | Manual review against coefficients |
| FR-8 | S | Return the K nearest content neighbours and their trending rate. | `/similar` response |
| FR-9 | C | Batch prediction: `POST /predict/batch` over a CSV. | — |

### 6.2 Training

| ID | Priority | Requirement | Verified by |
| --- | --- | --- | --- |
| FR-10 | M | `POST /train` accepts a CSV (multipart) or a server-side dataset path and returns `202` with `job_id`, `rows_received`, `status`. | Contract test |
| FR-11 | M | Training runs asynchronously; the POST does not block until completion. | Response time < 1 s on a 5 000-row upload |
| FR-12 | M | Two clean runs on the same dataset and seed produce identical metrics within float tolerance. | `make verify-repro` |
| FR-13 | M | Each run writes a new version. No artifact is ever overwritten in place. | Filesystem assertion after two runs |
| FR-14 | M | An empty CSV, or a header-only CSV, fails cleanly with `status: "failed"` and a reason. | Hostile-input suite |
| FR-15 | S | A trained model whose metrics fall below the minimum bar is written but **not promoted**. | Forced-bad-metrics test |
| FR-16 | S | A second run on an unchanged dataset reuses cached featurisation. | Timing comparison, logged |
| FR-17 | C | Roll back to a previous version via `POST /models/{version}/promote`. | — |

### 6.3 Status and health

| ID | Priority | Requirement | Verified by |
| --- | --- | --- | --- |
| FR-18 | M | `GET /status?job_id=` returns `queued \| training \| complete \| failed` with real `rows_total`, `rows_processed`, `rows_failed`. | Poll during a real run |
| FR-19 | M | `complete` is reported only when `rows_processed + rows_failed == rows_received`. | Unit test on the job state machine |
| FR-20 | M | A crash mid-training sets `failed` with the true processed count — never leaves `training` forever. | Kill-the-thread test |
| FR-21 | M | `GET /health` reports not-ok until a valid trained model is genuinely loaded and has cleared the metric bar. | Cold-start curl before training |
| FR-22 | S | The UI shows live row-level progress during training, not an indeterminate spinner. | Visual check on a large CSV |

### 6.4 UI

| ID | Priority | Requirement | Verified by |
| --- | --- | --- | --- |
| FR-23 | M | Enter or upload metadata, preview exactly what the server received, view the returned score. | Browser walkthrough |
| FR-24 | M | Display model version and held-out metrics alongside every score. | Visual check |
| FR-25 | M | Render `grounded: false` visually distinctly from a low score. | Visual check — see `04-uiux-design-brief.md §6.3` |
| FR-26 | S | Show the neighbour strip with each neighbour's trended/not badge. | Visual check |
| FR-27 | S | Show a live training progress bar driven by real `/status` counts. | Visual check |

### 6.5 Platform and hygiene

| ID | Priority | Requirement | Verified by |
| --- | --- | --- | --- |
| FR-28 | M | One command brings up ui + api + pipeline with zero manual steps. | `docker compose up` on a clean clone |
| FR-29 | M | Every dependency version pinned. No `latest`, no unpinned installs. | `grep` check in CI |
| FR-30 | M | All containers run as a non-root user. | `docker compose exec api id -u` ≠ 0 |
| FR-31 | M | Any API key is read from an environment variable; nothing secret in source or image. | `grep` for key patterns; `docker history` inspection |
| FR-32 | S | Serving image under 400 MB. | `docker images` |
| FR-33 | S | p95 `/predict` under 200 ms, measured, with the method stated. | `scripts/bench.py`, 500 requests, method in `REPORT.md` |

## 7. Non-functional requirements

| Category | Requirement | Rationale |
| --- | --- | --- |
| **Reproducibility** | Identical metrics across runs on the same dataset+seed. Zero tolerance — handout Part 5 gives no partial credit. | 10 marks, all-or-nothing |
| **Robustness** | Survives every item in handout §6.7: empty CSV, header-only CSV, missing field, unseen category, prediction before training. A clean error passes; a stack trace or dead container fails. | 10 marks |
| **Latency** | `/predict` p95 < 200 ms with enrichment off. Enrichment, when explicitly requested, is capped at 2 s and falls back rather than failing. | Stretch |
| **Startup ordering** | The API accepts connections and serves `/health` before a model exists; it just reports not-ok. It must not crash-loop waiting for a model. | 8 marks |
| **Observability** | Structured JSON logs with `request_id`; every prediction persisted with its version and grounding. | Report evidence |
| **Portability** | Runs on Linux and macOS, amd64 and arm64, from a clean clone with no host Python. | Judge runs it on their machine |
| **Data safety** | `./data` is mounted read-only. No pipeline step mutates a source file. | Handout Part 5 |

## 8. Success metrics

**Product success (what we claim in the report):**

| Metric | Target | Floor |
| --- | --- | --- |
| ROC-AUC (held-out test) | ≥ 0.75 | ≥ 0.60, else the model is not promoted |
| PR-AUC (held-out test) | ≥ 2× positive base rate | ≥ 1.2× base rate |
| Recall @ chosen threshold | ≥ 0.60 | reported honestly whatever it is |
| Precision @ chosen threshold | ≥ 2× base rate | reported honestly whatever it is |
| Ungrounded rate on in-distribution inputs | < 10% | — |
| Ungrounded rate on the hostile-input set | 100% for genuinely unseen categories | — |

**A model that misses these targets is not a failed project.** Handout Part 12 is explicit:
model correctness is 10 of 100 marks. A model that honestly reports weak metrics on a
clean, reproducible pipeline scores well. The failure mode we actually guard against is
reporting a strong number we cannot reproduce.

**Build success (what we must hit):**
- G1–G7 gates in `00-end-to-end-workflow.md §9` all passed on time.
- Handout Part 10 pre-freeze checklist: 11 of 11.
- `REPORT.md` committed by 8:00.

## 9. Assumptions

| # | Assumption | If wrong |
| --- | --- | --- |
| A1 | Datasets are downloaded to `./data` before 5:00. | Fall back to the bundled 100-row synthetic sample; the pipeline is dataset-agnostic. |
| A2 | External API calls may or may not be permitted (open question Q1). | The system is built enrichment-optional. Nothing breaks if TMDB is unreachable or forbidden. |
| A3 | Upload-time metadata is all we have at inference. Engagement counts do not exist yet for a new upload. | This is what makes leakage fatal — see `02-trd.md §6.4`. |
| A4 | Judges will retrain on *their* test dataset and compare against our report. | The pipeline must handle an unseen schema shape gracefully; column mapping is configurable. |
| A5 | Class imbalance is significant (positive rate roughly 2–10%). | Handled by `class_weight='balanced'` + PR-AUC reporting regardless of the actual rate. |

## 10. Out-of-scope, stated explicitly

Named here so that their absence reads as a decision rather than an omission:

- **No drift detection.** Trending patterns shift with season, platform algorithm changes
  and news cycles. We have no mechanism to notice this. Carried into `REPORT.md §9.6`.
- **No fairness or bias audit.** A model trained on historical trending data reproduces
  historical promotion bias — including toward dominant languages and established
  channels. We do not measure it and we do not claim it is absent.
- **No user personalisation.** The score is global, not per-viewer.
- **No cold-start channel modelling.** We have no channel/creator identity feature in v1,
  which means a brand-new creator and an established one with identical metadata score
  identically. That is arguably correct for the creator use case and arguably wrong for
  the curator one.

## 11. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q1 | Are external API calls permitted at this event? (handout 2.5) | D | 5:00 |
| Q2 | Is an LLM permitted for text feature engineering? (handout Part 12) | D | 5:00 |
| Q3 | Which datasets are actually on disk — does P-1 hold or do we take fallback P-1b? | A | 5:00 |
| Q4 | Does the operating threshold optimise F1, or hold a precision floor? Curator vs. creator differ here. | B | 6:30 |

## 12. Acceptance criteria

- [ ] Every `M` requirement in §6 has a passing test in `tests/`.
- [ ] The label definition in §5.1 is stated verbatim in `REPORT.md §9.3`.
- [ ] The UI never renders a score without a model version and held-out metrics.
- [ ] `grounded: false` renders visually distinctly from a low grounded score.
- [ ] All five handout §6.7 hostile inputs produce a clean, contract-shaped response.
- [ ] Two clean training runs produce byte-identical metric values.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial PRD, pre-build |
