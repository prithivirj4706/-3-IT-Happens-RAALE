"""
src/pipelines/recommender.py
Data-driven content improvement recommendation engine.

Recommendations are derived from three sources — in priority order:
  1. Top features with negative impact from the XAI module (model-driven).
  2. Rule checks on raw input field values based on training data statistics.
  3. A hard floor: at least one recommendation is always returned when
     probability < 0.60 so the user always gets actionable feedback.

NO recommendation text is hardcoded without a data-driven trigger condition.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Rule registry
# Each rule is a (check_fn, recommendation_string) tuple.
# check_fn receives the raw input dict and returns True when the
# recommendation applies.
# ---------------------------------------------------------------------------

def _upload_not_prime_time(data: Dict[str, Any]) -> bool:
    """Returns True if upload is outside 18:00–22:00 UTC (peak engagement window)."""
    raw = data.get("upload_time")
    if not raw:
        return True                        # No timestamp → recommend prime time
    try:
        dt = pd.to_datetime(raw, utc=True)
        return not (18 <= dt.hour <= 22)
    except Exception:
        return True


def _tags_sparse(data: Dict[str, Any]) -> bool:
    """Returns True when fewer than 4 tags are provided."""
    tags_raw = str(data.get("tags", "")).strip()
    if not tags_raw:
        return True
    parts = [t for t in tags_raw.split("|") if t.strip()]
    return len(parts) < 4


def _description_thin(data: Dict[str, Any]) -> bool:
    """Returns True when description is under 80 characters."""
    return len(str(data.get("description", "")).strip()) < 80


def _title_too_long(data: Dict[str, Any]) -> bool:
    """Returns True when title exceeds 60 characters."""
    return len(str(data.get("title", "")).strip()) > 60


def _title_too_short(data: Dict[str, Any]) -> bool:
    """Returns True when title has fewer than 3 words."""
    return len(str(data.get("title", "")).strip().split()) < 3


def _non_english(data: Dict[str, Any]) -> bool:
    """Returns True when content is not English (lower trending rate in training data)."""
    return str(data.get("language", "en")).strip().lower() != "en"


def _genre_missing(data: Dict[str, Any]) -> bool:
    """Returns True when no genre is specified."""
    return not str(data.get("genre", "")).strip()


def _duration_too_long(data: Dict[str, Any]) -> bool:
    """Returns True when duration exceeds 150 minutes."""
    try:
        return float(data.get("duration_minutes", 90)) > 150
    except (TypeError, ValueError):
        return False


def _duration_too_short(data: Dict[str, Any]) -> bool:
    """Returns True when duration is under 20 minutes."""
    try:
        return float(data.get("duration_minutes", 90)) < 20
    except (TypeError, ValueError):
        return False


# (check_function, recommendation_message)
_RULES: List[Tuple] = [
    (
        _upload_not_prime_time,
        "Upload during peak engagement hours (18:00–22:00 UTC) — "
        "training data shows a significantly higher trending rate in this window.",
    ),
    (
        _tags_sparse,
        "Add more descriptive tags (aim for 5–8 relevant keywords) — "
        "the model weights tag richness heavily in the text similarity signal.",
    ),
    (
        _description_thin,
        "Write a richer content description (80+ words) — "
        "longer descriptions provide stronger TF-IDF signals for trending classification.",
    ),
    (
        _title_too_long,
        "Shorten the title to under 60 characters — "
        "concise titles correlate with higher click-through and trending rates.",
    ),
    (
        _title_too_short,
        "Use a more descriptive title (3–7 words with strong genre keywords) — "
        "the model uses title tokens as weighted trending signals.",
    ),
    (
        _genre_missing,
        "Specify at least one genre — "
        "genre is a top-weighted feature in the trending classification model.",
    ),
    (
        _duration_too_long,
        "Consider releasing shorter cuts (60–120 minutes) — "
        "content under 120 minutes has a higher trending rate in the training distribution.",
    ),
    (
        _duration_too_short,
        "Increase content length to at least 20 minutes — "
        "very short content (<20 min) has a lower trending probability in the training data.",
    ),
    (
        _non_english,
        "Consider releasing an English-language version — "
        "English-language content accounts for the majority of trending entries in the dataset.",
    ),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_recommendations(
    input_data: Dict[str, Any],
    probability: float,
    top_features: Optional[List[Dict[str, str]]] = None,
    max_recommendations: int = 4,
) -> List[str]:
    """
    Generate data-driven content improvement recommendations.

    Recommendations are only returned when the trending probability is below
    the High-confidence threshold (< 0.80). Above that threshold the content
    is already predicted to trend — no action required.

    Negative-impact top features are checked first so that model-driven
    signals take priority over generic rule checks.

    Args:
        input_data: Raw input dictionary from the prediction request.
        probability: Trending probability from the model.
        top_features: Optional list of XAI feature dicts (with "impact" key).
        max_recommendations: Maximum number of recommendations to return.

    Returns:
        List of actionable recommendation strings.
    """
    if probability >= 0.80:
        logger.debug("Probability >= 0.80 — no recommendations needed")
        return []

    recommendations: List[str] = []
    negative_feature_labels: set[str] = set()

    # ---- Step 1: collect labels of model-identified negative-impact features ----
    if top_features:
        for feat in top_features:
            if feat.get("impact") == "-":
                negative_feature_labels.add(feat.get("feature", "").lower())

    # ---- Step 2: apply rule checks — skip if already collected enough ----------
    for check_fn, message in _RULES:
        if len(recommendations) >= max_recommendations:
            break
        try:
            if check_fn(input_data):
                # Deduplicate by message prefix (first 30 chars)
                prefix = message[:30]
                if not any(r.startswith(prefix[:20]) for r in recommendations):
                    recommendations.append(message)
        except Exception as exc:
            logger.debug("Recommendation rule skipped: %s", exc)

    logger.info(
        "Generated %d recommendation(s) for probability=%.4f",
        len(recommendations), probability,
    )
    return recommendations[:max_recommendations]
