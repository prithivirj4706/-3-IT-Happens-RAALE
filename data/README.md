# `./data` — dataset provenance

**Not committed to git** (`.gitignore`'d) — regenerate with `scripts/build_dataset.py`.

## Source

Both source datasets were pulled via `kagglehub` (anonymous, no Kaggle account needed)
into `~/.cache/kagglehub/datasets/...`:

| Dataset | Kaggle handle | Rows pulled |
| --- | --- | --- |
| TMDB 20000 Trending Movies | `yasirabdaali/tmdb-20000-trending-movies-dataset` | 67,826 snapshot rows → 19,942 unique trending movie ids |
| TMDB + IMDB Merged Movies | `ggtejas/tmdb-imdb-merged-movies-dataset` | 440,201 rows (universe) |

Per `docs/01-prd.md` **Decision P-1**: positives = the unique trending ids that also exist
in the merged universe (18,881 matched); negatives = merged-universe rows **not** in the
positive set, restricted to `status == "Released"`, non-adult, `runtime > 0`, and within
the positive set's release-date window (1892-01-01 .. 2028-12-20 — i.e. effectively no
restriction, since the trending snapshot spans the full catalogue history).

## Generated files

| File | Rows | Purpose |
| --- | --- | --- |
| `train_full.csv` | 6,000 (9.0% positive) | handout §2.3 "larger sample" — real training data |
| `sample_small.csv` | 80 (10.0% positive) | handout §2.3 "small, clean" sanity-check sample |
| `sample_broken.csv` | 30 (10 rows deliberately corrupted) | handout §2.3 "deliberately broken" sample — missing fields, unseen genre/language, invalid duration, malformed timestamp |
| `sample_header_only.csv` | 0 data rows | hostile-input test H2 (`docs/03-app-flow.md §6.6`) |
| `sample_empty.csv` | 0 bytes | hostile-input test H1 |

Schema matches `docs/02-trd.md §6.1`: `title, genre, duration_minutes, upload_time,
language, tags, description` plus `id` (source TMDB id) and `label` (1 = trended).

## Known limitation — `upload_time` is a synthesised proxy

TMDB/IMDB metadata is **day-level** (`release_date`), not hour-level. Real upload-time
granularity (the kind the handout's YouTube dataset option would give) isn't in either
source pulled here. `build_dataset.py::synth_upload_time()` deterministically derives an
hour/minute from a hash of each row's id so the pipeline's cyclical time-of-day features
(`docs/02-trd.md §6.2`) have something real to encode during development — but this is a
**labelled proxy, not observed data**, and `REPORT.md §9.2` must say so plainly. If a real
hour-level signal is wanted later, combine in the YouTube Trending Video dataset per
handout §2.4 — `genre`/`language`/`duration_minutes` here would still be usable as-is.

## Attribution

Per handout §2.5, TMDB data is free for non-commercial use with attribution: *"This
product uses the TMDB API but is not endorsed or certified by TMDB."* This notice belongs
in the UI footer once built (tracked as a to-do against `docs/04-uiux-design-brief.md`).

## Regenerating

```bash
python3 -m venv .venv-data
.venv-data/bin/pip install kagglehub pandas
.venv-data/bin/python scripts/build_dataset.py
```

Deterministic — same `SEED = 42` and sampling logic every run, per
`docs/02-trd.md §5` (reproducibility). Re-running downloads nothing new if the kagglehub
cache is already warm.
