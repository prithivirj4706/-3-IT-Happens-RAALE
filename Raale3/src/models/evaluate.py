"""
src/models/evaluate.py
Model evaluation module.

Computes a comprehensive metric suite for every trained candidate,
selects the champion model by primary metric, and serializes results.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_all(
    trained_results: Dict[str, Tuple[Pipeline, List[float]]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict,
) -> Dict[str, dict]:
    """
    Evaluate every trained Pipeline on the held-out test set.

    Metrics computed:
      - accuracy, precision, recall, f1 (at classification_threshold)
      - roc_auc

    Args:
        trained_results: Dict of model name -> (fitted Pipeline, cv_scores).
        X_test: Test feature DataFrame.
        y_test: Test target Series.
        config: Project configuration dictionary.

    Returns:
        Dict of model name -> metric dictionary.
    """
    threshold: float = config["evaluation"].get("classification_threshold", 0.5)
    primary_metric: str = config["model"].get("primary_metric", "roc_auc")

    all_metrics: Dict[str, dict] = {}

    for name, (pipeline, cv_scores) in trained_results.items():
        logger.info("Evaluating: %s on test set…", name)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        metrics = {
            "model_name": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_mean": round(float(np.mean(cv_scores)), 4),
            "cv_std": round(float(np.std(cv_scores)), 4),
            "classification_threshold": threshold,
            "test_set_size": len(y_test),
            "test_positive_rate": round(float(y_test.mean()), 4),
        }

        _log_metrics(name, metrics)
        all_metrics[name] = metrics

    return all_metrics


def select_best_model(
    all_metrics: Dict[str, dict],
    trained_results: Dict[str, Tuple[Pipeline, List[float]]],
    config: dict,
) -> Tuple[str, Pipeline, dict]:
    """
    Select the champion model by highest primary metric on the test set.

    Args:
        all_metrics: Dict of model name -> evaluated metrics.
        trained_results: Dict of model name -> (fitted Pipeline, cv_scores).
        config: Project configuration dictionary.

    Returns:
        Tuple of (champion name, champion Pipeline, champion metrics dict).
    """
    primary_metric: str = config["model"].get("primary_metric", "roc_auc")

    best_name = max(
        all_metrics.keys(),
        key=lambda name: all_metrics[name].get(primary_metric, 0.0),
    )
    best_pipeline, _ = trained_results[best_name]
    best_metrics = all_metrics[best_name]

    logger.info(
        "Champion model selected: %s | %s = %.4f",
        best_name, primary_metric.upper(), best_metrics[primary_metric],
    )
    return best_name, best_pipeline, best_metrics


def build_full_report(
    all_metrics: Dict[str, dict],
    best_name: str,
    feature_names: List[str],
) -> dict:
    """
    Assemble the final metrics.json report dictionary.

    Args:
        all_metrics: All evaluated model metrics.
        best_name: Name of the selected champion model.
        feature_names: List of feature names from the preprocessor.

    Returns:
        Structured report dictionary for JSON serialization.
    """
    return {
        "champion_model": best_name,
        "champion_metrics": all_metrics[best_name],
        "all_model_metrics": all_metrics,
        "feature_count": len(feature_names),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _log_metrics(name: str, metrics: dict) -> None:
    logger.info(
        "%s | Accuracy=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f | ROC-AUC=%.4f",
        name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["roc_auc"],
    )
