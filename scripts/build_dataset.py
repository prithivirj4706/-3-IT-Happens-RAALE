"""
One-off data-prep script (not application code — src/ never imports this).

Builds the labelled dataset per docs/01-prd.md Decision P-1:
  positives = TMDB 20000 Trending Movies (yasirabdaali/tmdb-20000-trending-movies-dataset)
  universe  = TMDB + IMDB Merged Movies (ggtejas/tmdb-imdb-merged-movies-dataset)
  negatives = universe minus positives, restricted to the positives' release-date window

Run once, locally, from the venv used to fetch the data:
    .venv-data/bin/python scripts/build_dataset.py

Outputs (all in ./data, all gitignored):
    train_full.csv    the "larger sample" (handout 2.3) — thousands of rows
    sample_small.csv  the "small, clean" sample (handout 2.3) — 50-100 rows
    sample_broken.csv the "deliberately broken" sample (handout 2.3)
"""
import hashlib
import random

import numpy as np
import pandas as pd

TRENDING_CSV = "/Users/prithviraj/.cache/kagglehub/datasets/yasirabdaali/tmdb-20000-trending-movies-dataset/versions/2/TMDbTrendingMovies.csv"
MERGED_CSV = "/Users/prithviraj/.cache/kagglehub/datasets/ggtejas/tmdb-imdb-merged-movies-dataset/versions/487/TMDB  IMDB Movies Dataset.csv"

OUT_DIR = "/Users/prithviraj/Desktop/ralee/data"
SEED = 42
TARGET_POSITIVE_RATE = 0.09     # matches the illustrative figure in docs/05-backend-schema.md §7
TARGET_TOTAL_ROWS = 6000        # "thousands of rows" per handout 2.3
NEGATIVE_OVERSAMPLE_POOL = 200_000  # how many universe rows to scan before sampling negatives

random.seed(SEED)
np.random.seed(SEED)


def normalise_genres(raw):
    if pd.isna(raw) or not str(raw).strip():
        return ""
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return "|".join(parts)


def normalise_keywords_to_tags(raw, max_tags=8):
    if pd.isna(raw) or not str(raw).strip():
        return ""
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    return "|".join(parts[:max_tags])


def synth_upload_time(row_id: str, release_date: pd.Timestamp) -> str:
    """
    Movie datasets carry day-level release_date, not hour-level upload time.
    We deterministically synthesise a time-of-day from a hash of the id so the
    pipeline's cyclical-time features (docs/02-trd.md §6.2) have something to
    encode — this is a labelled proxy, not observed data. See data/README.md.
    """
    h = int(hashlib.sha256(str(row_id).encode()).hexdigest()[:8], 16)
    hour = h % 24
    minute = (h // 24) % 60
    return f"{release_date.strftime('%Y-%m-%d')}T{hour:02d}:{minute:02d}:00Z"


def main():
    print("Loading positives (trending)...")
    trending = pd.read_csv(TRENDING_CSV, dtype={"id": "string"})
    trending = trending[trending["id"].notna()]
    trending["id"] = trending["id"].str.extract(r"(\d+)")[0]
    trending = trending[trending["id"].notna()]
    positive_ids = set(trending["id"].unique())
    print(f"  {len(positive_ids)} unique positive (trending) ids")

    trending["release_date_p"] = pd.to_datetime(trending["release_date"], errors="coerce")
    window_start = trending["release_date_p"].min()
    window_end = trending["release_date_p"].max()
    print(f"  positive release-date window: {window_start.date()} .. {window_end.date()}")

    usecols = ["id", "title", "runtime", "original_language", "release_date",
               "genres", "keywords", "status", "adult", "overview"]

    print("Scanning universe for positive matches + a negative candidate pool...")
    pos_rows = []
    neg_pool = []
    seen_ids = set()
    scanned = 0

    for chunk in pd.read_csv(MERGED_CSV, usecols=usecols, dtype={"id": "string"},
                              chunksize=100_000, low_memory=False):
        chunk = chunk[chunk["id"].notna()].copy()
        chunk["id"] = chunk["id"].str.extract(r"(\d+)")[0]
        chunk = chunk[chunk["id"].notna()]
        chunk = chunk[~chunk["id"].isin(seen_ids)]          # de-dup across chunks
        chunk = chunk[chunk["status"] == "Released"]
        chunk = chunk[chunk["adult"] != True]                # noqa: E712 — explicit CSV bool compare
        chunk["release_date_p"] = pd.to_datetime(chunk["release_date"], errors="coerce")
        chunk = chunk[chunk["release_date_p"].notna()]
        chunk = chunk[(chunk["release_date_p"] >= window_start) & (chunk["release_date_p"] <= window_end)]
        chunk = chunk[chunk["runtime"].fillna(0) > 0]

        is_pos = chunk["id"].isin(positive_ids)
        pos_rows.append(chunk[is_pos])
        neg_candidates = chunk[~is_pos]
        if len(neg_pool) < NEGATIVE_OVERSAMPLE_POOL:
            neg_pool.append(neg_candidates)

        seen_ids.update(chunk["id"].tolist())
        scanned += len(chunk)

    positives_df = pd.concat(pos_rows, ignore_index=True).drop_duplicates(subset="id")
    negatives_pool_df = pd.concat(neg_pool, ignore_index=True).drop_duplicates(subset="id")
    print(f"  matched {len(positives_df)} positives in universe (of {len(positive_ids)} trending ids)")
    print(f"  negative candidate pool: {len(negatives_pool_df)} rows (window + released + has runtime)")

    # --- assemble final labelled set at the target positive rate ---
    n_pos_target = min(len(positives_df), int(TARGET_TOTAL_ROWS * TARGET_POSITIVE_RATE))
    n_neg_target = TARGET_TOTAL_ROWS - n_pos_target

    positives_sample = positives_df.sample(n=n_pos_target, random_state=SEED)
    negatives_sample = negatives_pool_df.sample(n=min(n_neg_target, len(negatives_pool_df)), random_state=SEED)

    positives_sample = positives_sample.assign(label=1)
    negatives_sample = negatives_sample.assign(label=0)

    full = pd.concat([positives_sample, negatives_sample], ignore_index=True)
    full = full.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # shuffle row order only

    full["genre"] = full["genres"].apply(normalise_genres)
    full["tags"] = full["keywords"].apply(normalise_keywords_to_tags)
    full["language"] = full["original_language"]
    full["duration_minutes"] = full["runtime"].astype(int)
    full["upload_time"] = [
        synth_upload_time(rid, rd) for rid, rd in zip(full["id"], full["release_date_p"])
    ]
    full["description"] = full["overview"].fillna("")

    out_cols = ["id", "title", "genre", "duration_minutes", "upload_time", "language",
                "tags", "description", "label"]
    full_out = full[out_cols].copy()

    full_out.to_csv(f"{OUT_DIR}/train_full.csv", index=False)
    print(f"Wrote train_full.csv: {len(full_out)} rows, "
          f"positive_rate={full_out['label'].mean():.4f}")

    # --- small clean sample: stratified 80 rows ---
    small_pos = full_out[full_out.label == 1].sample(n=8, random_state=SEED)
    small_neg = full_out[full_out.label == 0].sample(n=72, random_state=SEED)
    small = pd.concat([small_pos, small_neg]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    small.to_csv(f"{OUT_DIR}/sample_small.csv", index=False)
    print(f"Wrote sample_small.csv: {len(small)} rows, positive_rate={small['label'].mean():.4f}")

    # --- deliberately broken sample: handout §2.3 / §6.7 ---
    broken = full_out.sample(n=30, random_state=SEED).reset_index(drop=True).copy()
    broken["duration_minutes"] = broken["duration_minutes"].astype("object")
    broken.loc[0, "genre"] = ""                                   # missing field
    broken.loc[1, "language"] = ""                                # missing field
    broken.loc[2, "upload_time"] = ""                             # null upload time
    broken.loc[3, "duration_minutes"] = ""                        # missing numeric
    broken.loc[4, "duration_minutes"] = -15                       # invalid numeric
    broken.loc[5, "genre"] = "Mumblecore"                         # unseen category (not in train_full)
    broken.loc[6, "language"] = "zzz-unknown"                     # unseen category
    broken.loc[7, "upload_time"] = "not-a-date"                   # malformed timestamp
    broken.loc[8, "tags"] = ""                                    # empty tags
    broken.loc[9] = broken.loc[9].apply(lambda v: v)              # untouched control row
    broken.loc[10, "title"] = ""                                  # missing title
    broken.to_csv(f"{OUT_DIR}/sample_broken.csv", index=False)
    print(f"Wrote sample_broken.csv: {len(broken)} rows (10 deliberately broken)")

    # header-only file, for hostile-input test H2 (docs/03-app-flow.md §6.6)
    pd.DataFrame(columns=out_cols).to_csv(f"{OUT_DIR}/sample_header_only.csv", index=False)
    print("Wrote sample_header_only.csv: 0 data rows")

    # totally empty file, for hostile-input test H1
    open(f"{OUT_DIR}/sample_empty.csv", "w").close()
    print("Wrote sample_empty.csv: 0 bytes")


if __name__ == "__main__":
    main()
