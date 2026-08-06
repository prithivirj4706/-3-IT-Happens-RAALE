"""
src/features/engineering.py
Feature engineering pipeline for the trending content predictor.

Produces:
  - Temporal cyclical features from upload_time.
  - Content metadata features (duration buckets, primary genre/language).
  - Text soup feature for TF-IDF vectorisation.
  - Title-level derived signals (length, word count, uppercase ratio).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Apply all feature engineering transforms to a cleaned DataFrame.

    Args:
        df: Cleaned DataFrame with original columns intact.
        config: Project configuration dictionary.

    Returns:
        DataFrame extended with all engineered feature columns.
    """
    logger.info("Starting feature engineering on %d rows", len(df))
    df = df.copy()

    df = _temporal_features(df)
    df = _duration_features(df, config)
    df = _text_soup(df)
    df = _title_signals(df)
    df = _language_features(df)
    df = _genre_features(df)

    logger.info(
        "Feature engineering complete. Output shape: %d rows x %d cols", *df.shape
    )
    return df


# ---------------------------------------------------------------------------
# Private feature builders
# ---------------------------------------------------------------------------

def _temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract cyclical and calendar features from the upload_time column.

    Produces:
      - upload_hour_sin / upload_hour_cos  (cyclical hour of day)
      - upload_dow_sin  / upload_dow_cos   (cyclical day of week)
      - is_weekend                         (1 if Saturday or Sunday)
      - upload_month                       (1–12 ordinal)
    """
    col = "upload_time"
    if col not in df.columns or not pd.api.types.is_datetime64_any_dtype(df[col]):
        logger.warning("Column '%s' missing or not parsed as datetime — skipping", col)
        return df

    dt = df[col].dt

    hour = dt.hour
    df["upload_hour_sin"] = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    df["upload_hour_cos"] = np.cos(2 * np.pi * hour / 24).astype(np.float32)

    dow = dt.dayofweek          # 0 = Monday, 6 = Sunday
    df["upload_dow_sin"] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df["upload_dow_cos"] = np.cos(2 * np.pi * dow / 7).astype(np.float32)

    df["is_weekend"] = (dow >= 5).astype(np.int8)
    df["upload_month"] = dt.month.astype(np.int8)

    # Drop raw datetime column after extraction (not model-consumable)
    df = df.drop(columns=[col])
    logger.info("Temporal features extracted from '%s'", col)
    return df


def _duration_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Bin duration_minutes into ordered categorical buckets.

    Produces:
      - duration_bucket: string category label.
      - log_duration: log1p transform for numeric models.
    """
    if "duration_minutes" not in df.columns:
        return df

    bins = config["features"].get(
        "duration_bins", [0, 30, 60, 90, 120, 999]
    )
    labels = config["features"].get(
        "duration_labels", ["very_short", "short", "medium", "long", "very_long"]
    )

    df["duration_bucket"] = pd.cut(
        df["duration_minutes"],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True,
    ).astype(str)

    df["log_duration"] = np.log1p(df["duration_minutes"]).astype(np.float32)
    logger.info("Duration features engineered")
    return df


def _text_soup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct a text soup column by concatenating genre (3×), tags (2×),
    and title (1×) for TF-IDF similarity vectorisation.

    Produces:
      - text_soup: whitespace-joined token string.
    """
    def build_soup(row: pd.Series) -> str:
        genre_tokens = " ".join(
            [t.replace("|", " ") for t in (row.get("genre") or "").split("|") if t] * 3
        )
        tag_tokens = " ".join(
            [t.replace("|", " ") for t in (row.get("tags") or "").split("|") if t] * 2
        )
        title_tokens = str(row.get("title") or "").lower()
        return f"{genre_tokens} {tag_tokens} {title_tokens}".strip()

    df["text_soup"] = df.apply(build_soup, axis=1)
    logger.info("text_soup column constructed")
    return df


def _title_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive numerical signals from the raw title string.

    Produces:
      - title_char_len:   total character count.
      - title_word_count: whitespace-split token count.
      - title_upper_ratio: fraction of alphabetic chars that are uppercase.
      - title_has_number: 1 if title contains a digit.
    """
    if "title" not in df.columns:
        return df

    titles: pd.Series = df["title"].fillna("").astype(str)

    df["title_char_len"] = titles.str.len().astype(np.int16)
    df["title_word_count"] = titles.str.split().str.len().fillna(0).astype(np.int8)

    def upper_ratio(t: str) -> float:
        alpha = [c for c in t if c.isalpha()]
        if not alpha:
            return 0.0
        return sum(1 for c in alpha if c.isupper()) / len(alpha)

    df["title_upper_ratio"] = titles.apply(upper_ratio).astype(np.float32)
    df["title_has_number"] = titles.str.contains(r"\d", regex=True).astype(np.int8)

    logger.info("Title signal features extracted")
    return df


def _language_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag whether the content is in English (dominant class) and
    normalize the language code to lowercase.
    """
    if "language" not in df.columns:
        return df
    df["language"] = df["language"].fillna("unknown").str.strip().str.lower()
    df["is_english"] = (df["language"] == "en").astype(np.int8)
    logger.info("Language features extracted")
    return df


def _genre_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the primary (first) genre token from the pipe-delimited genre field
    as a low-cardinality categorical feature.
    """
    if "genre" not in df.columns:
        return df
    df["primary_genre"] = (
        df["genre"].str.split("|").str[0].fillna("unknown").str.strip().str.lower()
    )
    logger.info("Primary genre feature extracted")
    return df
