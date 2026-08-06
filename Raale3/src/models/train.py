"""
src/models/train.py
Model training module.

Trains Logistic Regression, Random Forest, and XGBoost classifiers
inside a Pipeline with the fitted preprocessor, using stratified
train/test split and cross-validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform a stratified train/test split.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        config: Project configuration dictionary.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    test_size: float = config["data"].get("test_size", 0.2)
    seed: int = config["project"].get("random_seed", 42)
    stratify: bool = config["data"].get("stratify", True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if stratify else None,
    )

    logger.info(
        "Split — Train: %d rows (%.0f%% positive) | Test: %d rows (%.0f%% positive)",
        len(X_train), y_train.mean() * 100,
        len(X_test), y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def build_model_candidates(
    preprocessor: Any,
    config: dict,
) -> Dict[str, Pipeline]:
    """
    Construct sklearn Pipeline objects for each candidate model.
    The preprocessor is embedded as the first step so every candidate
    gets identical feature transforms.

    Args:
        preprocessor: Fitted ColumnTransformer preprocessor.
        config: Project configuration dictionary.

    Returns:
        Dictionary mapping model name to unfitted Pipeline.
    """
    seed: int = config["project"].get("random_seed", 42)
    mc = config["model"]

    lr_cfg = mc.get("logistic_regression", {})
    rf_cfg = mc.get("random_forest", {})
    xgb_cfg = mc.get("xgboost", {})

    candidates: Dict[str, Pipeline] = {
        "logistic_regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                C=lr_cfg.get("C", 1.0),
                max_iter=lr_cfg.get("max_iter", 1000),
                solver=lr_cfg.get("solver", "lbfgs"),
                class_weight="balanced",
                random_state=seed,
            )),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=rf_cfg.get("n_estimators", 200),
                max_depth=rf_cfg.get("max_depth", 10),
                min_samples_split=rf_cfg.get("min_samples_split", 5),
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "xgboost": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(
                n_estimators=xgb_cfg.get("n_estimators", 200),
                max_depth=xgb_cfg.get("max_depth", 6),
                learning_rate=xgb_cfg.get("learning_rate", 0.1),
                subsample=xgb_cfg.get("subsample", 0.8),
                colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
                scale_pos_weight=xgb_cfg.get("scale_pos_weight", 10),
                eval_metric=xgb_cfg.get("eval_metric", "logloss"),
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }

    models_to_train: List[str] = mc.get(
        "models_to_train", list(candidates.keys())
    )
    filtered = {k: v for k, v in candidates.items() if k in models_to_train}
    logger.info("Model candidates prepared: %s", list(filtered.keys()))
    return filtered


def train_all(
    candidates: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: dict,
) -> Dict[str, Tuple[Pipeline, List[float]]]:
    """
    Fit every candidate Pipeline on training data and compute
    stratified cross-validation ROC-AUC scores.

    Args:
        candidates: Dict of model name -> Pipeline.
        X_train: Training features.
        y_train: Training targets.
        config: Project configuration dictionary.

    Returns:
        Dict of model name -> (fitted Pipeline, list of CV fold scores).
    """
    seed: int = config["project"].get("random_seed", 42)
    cv_folds: int = config["model"].get("cv_folds", 5)
    primary_metric: str = config["model"].get("primary_metric", "roc_auc")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: Dict[str, Tuple[Pipeline, List[float]]] = {}

    for name, pipeline in candidates.items():
        logger.info("Training: %s", name)

        # Cross-validate on training set
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=primary_metric,
            n_jobs=-1,
        )
        logger.info(
            "%s | CV %s: %.4f ± %.4f",
            name, primary_metric.upper(),
            cv_scores.mean(), cv_scores.std(),
        )

        # Fit final model on full training set
        pipeline.fit(X_train, y_train)
        results[name] = (pipeline, cv_scores.tolist())
        logger.info("%s | Training complete", name)

    return results
