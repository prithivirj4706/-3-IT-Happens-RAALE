"""
src/data/cleaner.py
Data cleaning pipeline: deduplication, missing value imputation,
invalid value correction, and structural normalization.
"""

from __future__ import annotations

import re
from typing import Tuple

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame, config: dict) -> Tuple[pd.DataFrame, dict]:
    """
    Execute the full data cleaning pipeline on a raw DataFrame.

    Stages applied in order:
      1. Drop exact duplicates.
      2. Drop rows with missing target values.
      3. Impute missing text fields.
      4. Impute and coerce numeric fields.
      5. Coerce datetime fields.
      6. Normalize pipe-delimited categorical string fields.
      7. Drop configured columns (e.g. raw ID).
      8. Remove rows with non-positive duration.

    Args:
        df: Raw input DataFrame.
        config: Project configuration dictionary.

    Returns:
        Tuple of (cleaned DataFrame, cleaning audit report dict).
    """
    audit: dict = {"initial_rows": len(df)}
    target_col: str = config["data"]["target_column"]
    text_cols: list[str] = config["data"].get("text_columns", [])
    datetime_cols: list[str] = config["data"].get("datetime_columns", [])
    drop_cols: list[str] = config["data"].get("drop_columns", [])

    logger.info("Starting data cleaning on %d rows, %d columns", *df.shape)

    # -----------------------------------------------------------------------
    # Stage 1: Deduplicate
    # -----------------------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates()
    audit["duplicates_removed"] = before - len(df)
    logger.info("Deduplication: removed %d duplicate rows", audit["duplicates_removed"])

    # -----------------------------------------------------------------------
    # Stage 2: Drop rows with missing target
    # -----------------------------------------------------------------------
    before = len(df)
    df = df.dropna(subset=[target_col])
    audit["target_nulls_dropped"] = before - len(df)
    logger.info("Dropped %d rows with null target", audit["target_nulls_dropped"])

    # -----------------------------------------------------------------------
    # Stage 3: Impute missing text fields with empty string
    # -----------------------------------------------------------------------
    missing_text: dict[str, int] = {}
    for col in text_cols:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                df[col] = df[col].fillna("")
                missing_text[col] = int(n_missing)
    audit["text_nulls_imputed"] = missing_text
    logger.info("Text null imputation: %s", missing_text)

    # -----------------------------------------------------------------------
    # Stage 4: Coerce and impute numeric fields
    # -----------------------------------------------------------------------
    if "duration_minutes" in df.columns:
        df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
        n_invalid = df["duration_minutes"].isna().sum()
        median_dur = df["duration_minutes"].median()
        df["duration_minutes"] = df["duration_minutes"].fillna(median_dur)
        audit["duration_invalid_imputed"] = int(n_invalid)
        logger.info(
            "duration_minutes: coerced %d invalid values to median (%.1f)",
            n_invalid, median_dur,
        )

    # -----------------------------------------------------------------------
    # Stage 5: Coerce datetime columns
    # -----------------------------------------------------------------------
    for col in datetime_cols:
        if col in df.columns:
            before_dt = df[col].isna().sum()
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
            after_dt = df[col].isna().sum()
            audit[f"{col}_parse_failures"] = int(after_dt - before_dt)
            logger.info(
                "Datetime column '%s': %d parse failures", col, after_dt - before_dt
            )

    # -----------------------------------------------------------------------
    # Stage 6: Normalize pipe-delimited fields (genre, tags)
    # -----------------------------------------------------------------------
    for col in ["genre", "tags"]:
        if col in df.columns:
            df[col] = df[col].apply(_normalize_pipe_field)
    logger.info("Pipe-delimited fields normalized (genre, tags)")

    # -----------------------------------------------------------------------
    # Stage 7: Drop non-positive duration rows (invalid content)
    # -----------------------------------------------------------------------
    if "duration_minutes" in df.columns:
        before = len(df)
        df = df[df["duration_minutes"] > 0]
        audit["negative_duration_dropped"] = before - len(df)
        logger.info(
            "Removed %d rows with non-positive duration", audit["negative_duration_dropped"]
        )

    # -----------------------------------------------------------------------
    # Stage 8: Drop configured columns
    # -----------------------------------------------------------------------
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        audit["dropped_columns"] = cols_to_drop
        logger.info("Dropped columns: %s", cols_to_drop)

    # -----------------------------------------------------------------------
    # Stage 9: Reset index
    # -----------------------------------------------------------------------
    df = df.reset_index(drop=True)
    audit["final_rows"] = len(df)
    audit["final_columns"] = len(df.columns)
    logger.info(
        "Cleaning complete. Final shape: %d rows x %d columns", *df.shape
    )

    return df, audit


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _normalize_pipe_field(value: str | float) -> str:
    """
    Normalize a pipe-delimited string field.

    Lowercases tokens, strips whitespace, collapses multi-word phrases
    into single tokens (e.g. 'science fiction' -> 'sciencefiction'),
    and returns '' for null/empty inputs.

    Args:
        value: Raw field value.

    Returns:
        Normalized, pipe-joined string.
    """
    if pd.isna(value) or str(value).strip() == "":
        return ""
    tokens = [
        re.sub(r"\s+", "", token.strip().lower())
        for token in str(value).split("|")
        if token.strip()
    ]
    return "|".join(tokens)
