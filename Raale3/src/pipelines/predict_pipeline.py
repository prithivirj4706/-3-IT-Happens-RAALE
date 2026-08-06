"""
src/pipelines/predict_pipeline.py
Production-ready inference pipeline — v2 with Explainable AI.

Exposes predict() which:
  1. Validates raw input.
  2. Engineers features (identical to training).
  3. Runs the fitted Pipeline (preprocessor + classifier).
  4. Computes top feature attributions (XAI).
  5. Generates data-driven content improvement recommendations.
  6. Returns a fully enriched prediction payload.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from src.features.engineering import engineer_features
from src.explainability.explain import get_top_features
from src.pipelines.recommender import generate_recommendations
from src.utils.io import load_artifact, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton cache (load once, reuse across requests)
# ---------------------------------------------------------------------------
_pipeline: Optional[Any] = None
_config: Optional[dict] = None
_feature_names: Optional[List[str]] = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict(
    input_data: dict,
    config_path: str = "config/config.yaml",
) -> Dict[str, Any]:
    """
    Run a single-row inference and return a fully enriched prediction payload.

    Args:
        input_data: Dictionary with content metadata fields:
                    title, genre, tags, description, language,
                    duration_minutes, upload_time.
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary with keys:
          - "prediction"      : "Trending" | "Not Trending"
          - "probability"     : float in [0, 1]
          - "trend_score"     : int in [0, 100]
          - "confidence"      : "High" | "Medium" | "Low"
          - "top_features"    : list[{"feature": str, "impact": "+" | "-"}]
          - "recommendations" : list[str]  (empty when already trending)
          - "model_input"     : dict  (sanitized echo for audit)

    Raises:
        ValueError:        If required fields are missing.
        FileNotFoundError: If the model artifact is not found.
    """
    config = load_config(config_path)
    _validate_input(input_data)

    pipeline, feature_names = _get_pipeline_and_features(config_path, config)

    # ---- Feature engineering -----------------------------------------------
    df_input = _prepare_input_df(input_data, config)

    # ---- Core inference ----------------------------------------------------
    prob = float(pipeline.predict_proba(df_input)[:, 1][0])
    threshold: float = config["evaluation"].get("classification_threshold", 0.5)
    label = int(prob >= threshold)
    prediction_label = "Trending" if label == 1 else "Not Trending"

    # ---- Trend score (0–100) -----------------------------------------------
    trend_score = int(round(prob * 100))

    # ---- Confidence tier ----------------------------------------------------
    confidence = _get_confidence_tier(prob)

    # ---- Explainability (top features) -------------------------------------
    top_features = get_top_features(
        pipeline=pipeline,
        X_input=df_input,
        feature_names=feature_names,
        top_n=5,
    )

    # ---- Recommendations ---------------------------------------------------
    recommendations = generate_recommendations(
        input_data=input_data,
        probability=prob,
        top_features=top_features,
        max_recommendations=4,
    )

    result: Dict[str, Any] = {
        "prediction":      prediction_label,
        "probability":     round(prob, 4),
        "trend_score":     trend_score,
        "confidence":      confidence,
        "top_features":    top_features,
        "recommendations": recommendations,
        "model_input":     input_data,
    }

    logger.info(
        "Prediction: %s | Score: %d/100 | Confidence: %s | Features: %d | Recommendations: %d",
        prediction_label, trend_score, confidence,
        len(top_features), len(recommendations),
    )
    return result


def predict_batch(
    records: List[dict],
    config_path: str = "config/config.yaml",
) -> List[Dict[str, Any]]:
    """
    Run predictions on a list of input records.

    Args:
        records: List of input dictionaries.
        config_path: Path to the YAML configuration file.

    Returns:
        List of enriched prediction result dictionaries.
    """
    logger.info("Batch prediction: %d records", len(records))
    return [predict(record, config_path) for record in records]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = ["title", "genre", "language", "duration_minutes"]


def _validate_input(data: dict) -> None:
    """
    Validate required fields are present.

    Raises:
        ValueError: On missing required fields.
    """
    missing = [f for f in _REQUIRED_FIELDS if f not in data]
    if missing:
        raise ValueError(f"Missing required input fields: {missing}")


def _get_pipeline_and_features(
    config_path: str,
    config: dict,
) -> tuple[Any, List[str]]:
    """
    Lazy-load and cache the trained champion Pipeline and its feature names.

    Args:
        config_path: Path to YAML config (used as cache key sentinel).
        config: Loaded configuration dictionary.

    Returns:
        Tuple of (fitted Pipeline, list of feature name strings).

    Raises:
        FileNotFoundError: If the model artifact is not found.
    """
    global _pipeline, _config, _feature_names

    if _pipeline is None:
        _config = config
        model_path: str = config["serving"]["model_path"]
        _pipeline = load_artifact(model_path)
        logger.info("Prediction pipeline loaded from: %s", model_path)

        # Extract feature names directly from the fitted preprocessor
        try:
            _feature_names = list(
                _pipeline.named_steps["preprocessor"].get_feature_names_out()
            )
            logger.info("Feature names extracted: %d features", len(_feature_names))
        except Exception as exc:
            logger.warning("Could not extract feature names: %s — XAI disabled", exc)
            _feature_names = []

    return _pipeline, _feature_names  # type: ignore[return-value]


def _prepare_input_df(input_data: dict, config: dict) -> pd.DataFrame:
    """
    Convert raw input dict → feature-engineered single-row DataFrame.
    Applies identical transforms to training to prevent train-serve skew.

    Args:
        input_data: Raw input dictionary.
        config: Project configuration dictionary.

    Returns:
        Single-row DataFrame ready for the trained Pipeline.
    """
    row = {
        "title":            str(input_data.get("title", "")),
        "genre":            str(input_data.get("genre", "")),
        "tags":             str(input_data.get("tags", "")),
        "description":      str(input_data.get("description", "")),
        "language":         str(input_data.get("language", "en")),
        "duration_minutes": float(input_data.get("duration_minutes", 90)),
        "upload_time":      input_data.get("upload_time", pd.Timestamp.utcnow().isoformat()),
    }

    df = pd.DataFrame([row])

    df["upload_time"] = pd.to_datetime(df["upload_time"], errors="coerce", utc=True)
    if df["upload_time"].isna().all():
        df["upload_time"] = pd.Timestamp.utcnow()

    df = engineer_features(df, config)
    return df


def _get_confidence_tier(probability: float) -> str:
    """
    Map trending probability to confidence label.

    Thresholds:
      ≥ 0.80  → "High"
      ≥ 0.60  → "Medium"
      < 0.60  → "Low"

    Mirrors the same thresholds on the non-trending side:
      ≤ 0.20  → "High"    (highly confident it will NOT trend)
      ≤ 0.40  → "Medium"
      > 0.40  → "Low"

    Args:
        probability: Model output probability in [0, 1].

    Returns:
        "High", "Medium", or "Low".
    """
    if probability >= 0.80 or probability <= 0.20:
        return "High"
    elif probability >= 0.60 or probability <= 0.40:
        return "Medium"
    else:
        return "Low"
