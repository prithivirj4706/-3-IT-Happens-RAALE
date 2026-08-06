"""
src/features/preprocessor.py
Builds and fits the scikit-learn preprocessing pipeline.

Handles:
  - TF-IDF vectorisation of the text_soup column.
  - Standard scaling of numerical columns.
  - One-Hot / Ordinal encoding of categorical columns.
  - Assembles everything into a single ColumnTransformer.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Column lists — derived from the feature engineering output
# ---------------------------------------------------------------------------
NUMERIC_COLS: List[str] = [
    "duration_minutes",
    "log_duration",
    "title_char_len",
    "title_word_count",
    "title_upper_ratio",
    "upload_month",
    "upload_hour_sin",
    "upload_hour_cos",
    "upload_dow_sin",
    "upload_dow_cos",
]

BINARY_COLS: List[str] = [
    "is_weekend",
    "is_english",
    "title_has_number",
]

CATEGORICAL_COLS: List[str] = [
    "language",
    "duration_bucket",
    "primary_genre",
]

TEXT_COL: str = "text_soup"


def build_preprocessor(config: dict) -> ColumnTransformer:
    """
    Construct an unfitted ColumnTransformer preprocessing pipeline.

    Args:
        config: Project configuration dictionary.

    Returns:
        Unfitted ColumnTransformer ready to be fit on training data.
    """
    max_features: int = config["features"].get("max_tfidf_features", 3000)

    # --- Text branch: TF-IDF on text_soup ---
    text_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            dtype=np.float32,
            strip_accents="unicode",
            analyzer="word",
        )),
    ])

    # --- Numeric branch: StandardScaler ---
    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler()),
    ])

    # --- Categorical branch: OneHotEncoder ---
    categorical_pipeline = Pipeline([
        ("ohe", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_pipeline, TEXT_COL),
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("binary", "passthrough", BINARY_COLS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    logger.info(
        "Preprocessor built — TF-IDF(max=%d), %d numeric, %d binary, %d categorical",
        max_features, len(NUMERIC_COLS), len(BINARY_COLS), len(CATEGORICAL_COLS),
    )
    return preprocessor


def fit_preprocessor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
) -> ColumnTransformer:
    """
    Fit the ColumnTransformer on training data.

    Args:
        preprocessor: Unfitted ColumnTransformer.
        X_train: Training feature DataFrame.

    Returns:
        Fitted ColumnTransformer.
    """
    logger.info("Fitting preprocessor on %d training rows…", len(X_train))
    preprocessor.fit(X_train)
    logger.info("Preprocessor fitted successfully")
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extract all output feature names from a fitted ColumnTransformer.

    Args:
        preprocessor: Fitted ColumnTransformer.

    Returns:
        List of feature name strings.
    """
    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = [f"feature_{i}" for i in range(preprocessor.transform(
            pd.DataFrame()
        ).shape[1])]
    logger.info("Extracted %d feature names from preprocessor", len(names))
    return names


def prepare_features(
    df: pd.DataFrame,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split a DataFrame into features (X) and target (y).

    Args:
        df: Engineered DataFrame containing all features and target.
        target_col: Name of the target column.

    Returns:
        Tuple of (X feature DataFrame, y target Series).
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    # Keep only the columns the preprocessor expects
    all_feature_cols = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS + [TEXT_COL]
    available_cols = [c for c in all_feature_cols if c in df.columns]

    X = df[available_cols].copy()
    y = df[target_col].astype(int)

    logger.info("Feature matrix shape: %s | Target shape: %s", X.shape, y.shape)
    return X, y
