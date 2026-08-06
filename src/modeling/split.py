"""
Deterministic hash-based splitting and seed control — docs/02-trd.md §5.
`shuffle=True` train_test_split is banned in this codebase: it is stable
only if row order and row count are stable, which a growing dataset never
guarantees. A hash of a stable row id is order-independent, size-independent
and reconstructible by anyone who knows the salt.
"""
import hashlib
import os
import random

import numpy as np


def set_all_seeds(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    random.seed(seed)
    np.random.seed(seed)


def derive_row_id(row: dict) -> str:
    if row.get("id"):
        return str(row["id"])
    key = f"{row['title']}|{row['upload_time'].isoformat()}|{row['duration_minutes']}"
    return hashlib.sha256(key.encode()).hexdigest()


def assign_split(row_id: str, salt: str) -> str:
    h = hashlib.sha256(f"{salt}:{row_id}".encode()).hexdigest()
    bucket = int(h[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def dataset_fingerprint(rows: list[dict]) -> str:
    """Order-independent hash of the cleaned dataset."""
    parts = sorted(
        f"{r['row_id']}|{r['title']}|{r['duration_minutes']}|{r['upload_time'].isoformat()}|"
        f"{r['language']}|{','.join(sorted(r['genre_tokens']))}|{r.get('label')}"
        for r in rows
    )
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
