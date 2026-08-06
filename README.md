# IT Happens @ RAALE #3 — Trending Content Prediction

A metadata-in, trend-score-out ML service: a versioned, honestly-evaluated classifier that
predicts whether newly uploaded content is likely to trend, backed by a content-similarity
engine (adapted from
[entbappy/Movie-Recommender-System-Using-Machine-Learning](https://github.com/entbappy/Movie-Recommender-System-Using-Machine-Learning))
that supplies both a human-checkable evidence trail and a real model feature.

**Status: planning complete, build not yet started.** This repository currently holds the
full pre-build documentation set. Implementation begins on explicit go-ahead — see
[`docs/06-implementation-plan.md`](docs/06-implementation-plan.md).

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

## Once building starts

```bash
docker compose up
```

brings up `ui`, `api`, and the feature/model pipeline with zero manual steps — see
`docs/03-app-flow.md §6.1` for the expected cold-start behaviour and `docs/06-implementation-plan.md §3`
for the full repository layout this will produce.
