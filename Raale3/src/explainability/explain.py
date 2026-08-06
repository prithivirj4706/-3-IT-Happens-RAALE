"""
src/models/explain.py
Feature attribution module for Explainable AI (XAI).

Supports:
  - LogisticRegression: signed contribution = coef[i] × feature_value[i]
  - RandomForest / XGBoost: global feature_importances_ × feature sign
    (approximation; use SHAP for per-instance accuracy when compute budget allows)

Returns top-N human-readable feature attributions with impact direction.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

try:
    import scipy.sparse as sp
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Feature name → human-readable label mapping
# Ordered from most specific to most general to avoid partial-match conflicts.
# ---------------------------------------------------------------------------
_FEATURE_LABEL_MAP: List[tuple[str, str]] = [
    # Numeric / temporal
    ("numeric__log_duration",           "Content duration"),
    ("numeric__duration_minutes",       "Content duration"),
    ("numeric__title_char_len",         "Title character length"),
    ("numeric__title_word_count",       "Title word count"),
    ("numeric__title_upper_ratio",      "Title uppercase ratio"),
    ("numeric__upload_hour_sin",        "Upload hour (cyclical)"),
    ("numeric__upload_hour_cos",        "Upload hour (cyclical)"),
    ("numeric__upload_dow_sin",         "Upload day-of-week"),
    ("numeric__upload_dow_cos",         "Upload day-of-week"),
    ("numeric__upload_month",           "Upload month"),
    # Binary flags
    ("binary__is_weekend",              "Weekend upload"),
    ("binary__is_english",              "English language content"),
    ("binary__title_has_number",        "Title contains a number"),
    # Categorical (prefix match)
    ("categorical__language_",          "Language"),
    ("categorical__duration_bucket_",   "Duration category"),
    ("categorical__primary_genre_",     "Genre"),
    # Text soup TF-IDF (prefix match — extract keyword after last __)
    ("text__tfidf__",                   "keyword"),
]


def _humanize(feature_name: str) -> str:
    """
    Convert a raw ColumnTransformer feature name into a human-readable label.

    Args:
        feature_name: Raw name from preprocessor.get_feature_names_out().

    Returns:
        Human-readable string.
    """
    for prefix, label in _FEATURE_LABEL_MAP:
        if feature_name.startswith(prefix):
            if label == "keyword":
                kw = feature_name.replace(prefix, "").replace("_", " ")
                return f'Keyword: "{kw}"'
            return label
    # Fallback: clean up underscores
    return re.sub(r"^[a-z]+__", "", feature_name).replace("_", " ").title()


def get_top_features(
    pipeline: Any,
    X_input: pd.DataFrame,
    feature_names: List[str],
    top_n: int = 5,
) -> List[Dict[str, str]]:
    """
    Compute the top contributing features for a single prediction row.

    Strategy:
      - LogisticRegression: signed contribution = coef[i] × transformed_value[i].
        Positive contribution → pushes prediction toward "Trending".
      - RandomForest / XGBoost: global feature_importances_ weighted by the
        sign of the transformed feature value (non-zero presence = relevant).

    Args:
        pipeline: Fitted sklearn Pipeline with named steps "preprocessor" and
                  "classifier".
        X_input: Single-row feature DataFrame (post-engineering).
        feature_names: Ordered list of feature names from the preprocessor.
        top_n: Number of top features to return.

    Returns:
        List of dicts with keys "feature" (human label) and "impact" ("+" or "-").
        Returns an empty list on any failure to avoid breaking the API.
    """
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier  = pipeline.named_steps["classifier"]

        # ---- Transform input row ------------------------------------------------
        X_transformed = preprocessor.transform(X_input)

        # Ensure dense (TF-IDF branch may produce sparse)
        if _HAS_SCIPY and sp.issparse(X_transformed):
            X_transformed = X_transformed.toarray()

        x: np.ndarray = np.asarray(X_transformed[0], dtype=np.float64)

        # ---- Per-model attribution strategy ------------------------------------
        classifier_type = type(classifier).__name__

        if classifier_type == "LogisticRegression":
            # coef_ shape: (1, n_features) for binary classification
            coef = classifier.coef_[0].astype(np.float64)
            contributions = coef * x                         # signed, per-feature
        else:
            # RF / XGBoost: global importances × sign of feature value
            importances = classifier.feature_importances_.astype(np.float64)
            # nonzero feature values are "active"; sign shows direction
            contributions = importances * np.sign(x)

        # ---- Sort by |contribution| and deduplicate by readable label ----------
        paired = list(zip(feature_names, contributions))
        paired.sort(key=lambda t: abs(t[1]), reverse=True)

        seen_labels: set[str] = set()
        result: List[Dict[str, str]] = []

        for fname, contrib in paired:
            if contrib == 0.0:
                continue
            label = _humanize(fname)
            if label in seen_labels:
                continue
            seen_labels.add(label)
            result.append({
                "feature": label,
                "impact": "+" if contrib > 0 else "-",
            })
            if len(result) >= top_n:
                break

        logger.debug("Top features extracted: %s", result)
        return result

    except Exception as exc:
        logger.warning("Feature attribution skipped due to error: %s", exc)
        return []
