# Implementation Plan — Phase by Phase

| Field | Value |
| --- | --- |
| **Document** | `06-implementation-plan.md` |
| **Project** | IT Happens @ RAALE #3 — Trending Content Prediction |
| **Version** | 1.0 |
| **Status** | Draft — awaiting build approval |
| **Owner** | Prithiviraj G S |
| **Last updated** | 2026-08-06 |
| **Related documents** | All of `docs/00` … `docs/05` |

---

## 1. Purpose

The build order. Each phase names its owner (from `00-end-to-end-workflow.md §8`), its
exit test, and what to do if the clock runs out mid-phase. This is the document to reread
at every checkpoint.

**Standing rule for the whole plan:** build the pipe before the model (handout §6.2).
Nothing in Phase 3 (real training) starts before Phase 1 (skeleton) passes its exit test.

## 2. Scope

**In scope** — repository scaffold, phase sequencing, exit tests, fallback-if-late for
every phase, commit discipline, the pre-freeze checklist, and how `REPORT.md` gets written.

**Out of scope** — the content of each phase's design, which lives in `02`–`05`. This
document sequences; it does not redesign.

## 3. Repository scaffold (created in Phase 0)

```
.
├── docs/                         this documentation set
├── data/                         .gitignore'd source CSVs
├── models/                       .gitignore'd artifacts (MANIFEST.json IS committed, empty)
├── ui/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── src/
│   ├── api/                      routers, job runner, readiness gate
│   ├── features/                 clean, encode, similarity, neighbour (02-trd §4.1)
│   ├── modeling/                 split, train, evaluate, explain
│   ├── enrichment/                tmdb client, cache
│   └── store/                    manifest, loader, schema.sql
├── scripts/
│   ├── bench.py                  latency measurement
│   └── diff_metrics.py           reproducibility diff
├── tests/
│   ├── test_no_leakage.py
│   ├── test_denylist.py
│   ├── test_hostile.py
│   ├── test_status_honesty.py
│   └── fixtures/
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.ui
├── docker-compose.yml
├── requirements-serve.txt
├── requirements-train.txt
├── Makefile
├── .env.example
├── .gitignore
└── REPORT.md                     written last, in Phase 6
```

## 4. Phase sequence

Mirrors handout Part 8 exactly, with our four owners from `00-end-to-end-workflow.md §8`
(A = Pipeline, B = Model, C = API, D = UI + Ops) mapped onto it.

### Phase 0 — Contracts frozen (5:00–5:10)

| | |
| --- | --- |
| **Owner** | Everyone |
| **Does** | Read `03-app-flow.md §5` aloud together. Confirm the four owner roles. Create the scaffold in §3. First commit. |
| **Exit test (G0)** | Every person can state, unprompted, what they own and what shape their inputs/outputs are. |
| **If late** | Cannot be late — this phase is reading and typing directory names. |

### Phase 1 — Skeleton, dummy logic (5:10–5:35)

| | |
| --- | --- |
| **Owner** | C (API) drives; A/B/D build their real modules in parallel against the frozen contract |
| **Does** | Handout §6.2, literally: `ui` submits and shows "submitted"; `/train` accepts a CSV and writes a dummy `metrics.json`, returns a fake `job_id`; `/status` returns hardcoded `complete`; `/predict` returns a hardcoded score with `grounded: false`. `docker-compose.yml` wires both containers. |
| **Exit test (G1)** | `docker compose up` on a clean checkout → open the UI → submit a metadata form → see a canned ungrounded response, end to end, one command. |
| **If late** | This phase is not allowed to run late — it is the highest-leverage 25 minutes in the schedule (handout: *"the single most important paragraph in the document"*). If G1 is not met by 5:40, drop UI polish from Phase 2 to protect it, not the reverse. |

**Commit at 5:35 regardless of state.**

### Phase 2 — Real UI (5:35–6:00)

| | |
| --- | --- |
| **Owner** | D |
| **Does** | Build `04-uiux-design-brief.md` §5–§6: form, preview panel (renders the real outgoing JSON), score card with the three states (§6.3) wired to whatever `/predict` currently returns, honesty ribbon reading `/health`. |
| **Exit test (G2)** | A real metadata record can be typed, previewed exactly as it will be sent, submitted, and the (still-dummy) response renders in the correct one of the three score-card states. |
| **If late** | Ship P1 (form + score card) and cut P3 (evidence strip) — it is explicitly the first thing to drop per `04-uiux-design-brief.md §10 Q13`. |

### Phase 3 — Real feature pipeline + training (6:00–6:30)

| | |
| --- | --- |
| **Owner** | A (pipeline) + B (model), in parallel — A's encoders and B's training loop meet at the `fit()` call |
| **Does** | `02-trd.md §4`–§7: cleaning, hash split (§5.1), encoders fitted train-only, similarity index (§4.3), OOF neighbour feature (§4.4) **or its Phase-3b fallback below**, Logistic Regression baseline, `class_weight=balanced`, evaluation (§9), `metrics_v1.json` written for real. |
| **Exit test (G3)** | `python -m src.train --data data/sample.csv` produces `metrics_v1.json` with non-hardcoded, plausible held-out numbers, and `make verify-repro` passes on the first attempt. |
| **If late** | **Phase-3 fallback ladder, in order:** (1) skip the OOF neighbour feature — ship the classifier on metadata-only features, expose `/similar` as a pure retrieval feature with no model dependency; (2) skip the RF/XGB upgrade — ship Logistic Regression only, note it in the report as a scoped-down decision, not a failure; (3) skip TF-IDF entirely if even the soup construction is behind — the similarity engine can run on a much smaller multi-hot genre+tag vector and still produce a defensible `/similar`. **Never skip the held-out evaluation itself** — that is 10+10 marks and the entire point of Part 1. |

**This is the phase most likely to overrun. Its fallback ladder exists precisely so a
delay here degrades gracefully instead of endangering Phase 4–6.**

### Phase 4 — Real API: status and health (6:30–7:00)

| | |
| --- | --- |
| **Owner** | C |
| **Does** | Wire `/status` to real `training_jobs` row counts (`05-backend-schema.md §8`); implement the readiness state machine (`02-trd.md §10`) so `/health` is genuinely not-ok pre-training; wire the job runner to A/B's real pipeline from Phase 3. |
| **Exit test (G4)** | `curl /status?job_id=...` during a real run shows row counts that visibly climb and match what the terminal training log says. `curl /health` before any training returns 503 with `reason: "no_model_loaded"`. |
| **If late** | The row-count honesty invariant (`05-backend-schema.md §8.1`) and the pre-training 503 are both **must-have** (FR-19, FR-21) — this phase's core cannot be cut. If short on time, cut the `phase` sub-field and the row-error sample from `/status`, keep the counts and the enum. |

### Phase 5 — Real predictions (7:00–7:20)

| | |
| --- | --- |
| **Owner** | C + A |
| **Does** | Wire `/predict` to the real loaded model (`02-trd.md §10` loader), apply the grounding rules (`02-trd.md §8`), wire `/similar` (`03-app-flow.md §5.6`), connect the UI's evidence strip. |
| **Exit test (G5)** | A real, in-distribution metadata record gets a grounded, correctly-shaped score with `top_features`. The **same UI**, given a genre typed as free text that was never in training, returns `grounded: false` with a human `detail` string — checked live, not assumed. |
| **If late** | Ship grounding rules 1–3 only (no model, schema mismatch, unseen category) and defer rules 4–6 (neighbour-distance OOD, low-confidence abstain, degraded-input) — rule 3 alone already satisfies the handout's explicit example (Part 4: "an unseen category with no fallback encoding"). |

### Phase 6 — Hardening (7:20–7:25)

| | |
| --- | --- |
| **Owner** | D, everyone reviews |
| **Does** | Run the full `03-app-flow.md §6.6` hostile-input matrix by hand with `curl`; confirm non-root (`docker compose exec api id -u`); confirm no unpinned deps (`grep -R "latest\|>=" requirements*.txt`, expect nothing); confirm no secret in source (`grep -R "api_key.*=.*['\"]" src/ ui/`, expect nothing); run `make verify-repro` one final time. |
| **Exit test (G6)** | Handout Part 10's 11-item checklist passes item by item, called aloud by the timekeeper. |
| **If late** | This is a checklist, not new code — it does not get cut, it gets triaged: non-root and env-var secrets are non-negotiable (near-zero effort, direct marks in 7.1 #9/#11 and Part 11 hygiene); the full hostile-input sweep may be reduced to H3/H4/H5/H7 (the four the handout calls out by name) if time is critical. |

**7:25 — BUILD FREEZE. Commit and push. Nothing further is edited.**

### Phase 7 — Report (7:25–8:00, +7:20–7:25 overlap allowed for drafting)

| | |
| --- | --- |
| **Owner** | Everyone; D assembles |
| **Does** | Write `REPORT.md` per handout Part 9, assembled from decision blocks already written across `01`–`06` §5 sections (see `00-end-to-end-workflow.md §11`). Fill in the results table (§9.4) from actual `/predict` calls made during Phase 5–6, not invented ones. |
| **Exit test (G7)** | `REPORT.md` committed and pushed by 8:00, with all seven handout subsections present and the "why the failures failed" paragraph (9.4) actually written, not skipped. |
| **If late** | §9.1–9.4 are non-negotiable — they carry the marks. §9.5's "one dead end" is the first thing to compress into a single sentence if minutes are short. |

## 5. Phase dependency graph

```mermaid
flowchart TD
    P0["Phase 0<br/>Contracts frozen"] --> P1["Phase 1<br/>Skeleton, dummy logic"]
    P1 --> P2["Phase 2<br/>Real UI"]
    P1 --> P3["Phase 3<br/>Real pipeline + training"]
    P2 --> P4["Phase 4<br/>Real /status /health"]
    P3 --> P4
    P4 --> P5["Phase 5<br/>Real /predict + /similar"]
    P5 --> P6["Phase 6<br/>Hardening"]
    P6 --> P7["Phase 7<br/>Report"]

    P3 -.fallback ladder.-> P3b["metadata-only classifier<br/>no OOF neighbour feature<br/>LogReg only"]
    P3b -.-> P4
```

Phase 2 and Phase 3 run **concurrently** after Phase 1 — this is the parallelism the four
-owner split in `00-end-to-end-workflow.md §8` exists for. Phase 4 is the join point: it
needs both a UI that can display a real response and a pipeline that can produce one.

## 6. Commit discipline

Commit at the end of **every** phase, not only at the freeze:

```bash
git add -A && git commit -m "phase 1: skeleton — ui/api/pipeline wired, dummy logic"
```

Rationale, stated directly by the handout: *"Work that is not committed does not exist."*
A phase that is 90% done and uncommitted at a crash is 0% done. A phase that is 60% done
and committed is a real fallback for the next phase.

## 7. Pre-freeze checklist (handout Part 10, run at Phase 6)

- [ ] Fresh training run from a clean environment works
- [ ] No unpinned `latest` dependency anywhere
- [ ] Any API key comes from an environment variable, not hard-coded
- [ ] Processes/containers run as non-root
- [ ] `/health` reports not-ok before a valid model is genuinely loaded
- [ ] `/status` reports real row counts, including failures, not a hardcoded value
- [ ] API survives an empty dataset, a malformed row, and a prediction request sent before training
- [ ] A second training run on the same dataset does not change the reported metrics
- [ ] Predictions include the model version and confidence, and say so honestly when ungrounded
- [ ] `REPORT.md` committed
- [ ] Everything pushed

## 8. Marking-to-phase traceability

So every phase's time is spent where the marks are (handout Part 11, 100 total):

| Phase | Marks it primarily earns | Points |
| --- | --- | --- |
| 1 (Skeleton) | Pipeline runs clean, first time, no manual steps | 15 |
| 3 (Pipeline+training) | Correct architecture; reproducible training | 10 + 10 |
| 3/5 (Model+grounding) | Model honesty | 10 |
| 4 (Status/health) | Healthcheck and readiness ordering | 8 |
| 5 (Predict) | API correctness and input handling | 10 |
| 6 (Hardening) | Hygiene | 7 |
| 2 (UI) | UI works end to end | 5 |
| 7 (Report) | Methods/decisions, results interpretation, process/honesty | 12 + 8 + 5 |

**Reading this table the other way round:** Phases 3, 5 and 7 together are 55 of 100
marks. If the clock forces a cut anywhere, it is cut from Phase 2's polish or Phase 6's
stretch items — never from held-out evaluation, grounding, or the report.

## 9. Decisions

> **Decision (I-1):** Phase 3 gets a named three-step fallback ladder; no other phase does.
> **Options considered:** a single global "if we're behind, cut the UI" rule; per-phase
> time-boxing with hard cutoffs and no fallback detail.
> **Chosen because:** Phase 3 is where the ML actually happens and is empirically the
> highest-variance phase — OOF computation, calibration and threshold selection all have
> real failure modes, unlike wiring an HTTP route. A generic "cut something" instruction
> under time pressure tends to cut whatever is easiest to cut (the UI, ironically the
> lowest-risk phase), not whatever protects the most marks. Naming the ladder in advance
> means the decision is made now, calmly, not at 6:45 under pressure.
> **Cost accepted:** this document is longer.
> **Would revisit if:** the team's prior hackathon data showed a different phase was the
> actual bottleneck.

## 10. Open questions

| # | Question | Owner | Needed by |
| --- | --- | --- | --- |
| Q18 | Do we have four people, or fewer? The owner split in §4 assumes four; with fewer, Phase 2/3 concurrency is lost and the fallback ladder becomes the default path, not a contingency. | Prithiviraj | 5:00 |
| Q19 | Confirm this plan is approved to start building. | Prithiviraj | now |

## 11. Acceptance criteria

- [ ] Every phase in §4 has a stated owner, exit test, and fallback.
- [ ] The repository scaffold in §3 exists before Phase 1 begins.
- [ ] A commit exists at the end of every phase (§6), checkable via `git log --oneline`.
- [ ] The Part 10 checklist in §7 is run and checked off at Phase 6, not assumed.
- [ ] `REPORT.md` exists and is pushed before 8:00.

---

### Change log

| Version | Date | Author | Change |
| --- | --- | --- | --- |
| 1.0 | 2026-08-06 | Prithiviraj G S | Initial phase plan, pre-build |
