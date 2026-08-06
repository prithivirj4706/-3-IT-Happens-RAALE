"""
src/pipelines/train_pipeline.py
End-to-end orchestrator for the training workflow.

Executes every stage in sequence:
  1. Load config
  2. Load raw data
  3. Clean data
  4. Engineer features
  5. Prepare feature matrix
  6. Train/test split
  7. Build and fit preprocessor
  8. Train all model candidates
  9. Evaluate on test set
  10. Select champion model
  11. Serialize artifacts (model, preprocessor, metrics, feature names)
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.data.cleaner import clean
from src.features.engineering import engineer_features
from src.features.preprocessor import (
    build_preprocessor,
    fit_preprocessor,
    get_feature_names,
    prepare_features,
)
from src.models.evaluate import build_full_report, evaluate_all, select_best_model
from src.models.train import build_model_candidates, split_data, train_all
from src.utils.io import load_config, save_artifact, save_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_training_pipeline(config_path: str = "config/config.yaml") -> dict:
    """
    Execute the full end-to-end ML training pipeline.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing champion model name and test-set metrics.
    """
    t_start = time.time()
    logger.info("=" * 60)
    logger.info("CONTENT TRENDING PREDICTOR — TRAINING PIPELINE START")
    logger.info("=" * 60)

    # ------------------------------------------------------------------
    # Stage 1: Load configuration
    # ------------------------------------------------------------------
    config = load_config(config_path)
    seed = config["project"]["random_seed"]
    target_col = config["data"]["target_column"]

    # ------------------------------------------------------------------
    # Stage 2: Load raw data
    # ------------------------------------------------------------------
    train_path = config["data"]["train_path"]
    logger.info("Loading raw data from: %s", train_path)
    df_raw = pd.read_csv(train_path)
    logger.info("Raw data loaded: %d rows × %d columns", *df_raw.shape)

    # ------------------------------------------------------------------
    # Stage 3: Data cleaning
    # ------------------------------------------------------------------
    df_clean, audit = clean(df_raw, config)
    logger.info("Cleaning audit: %s", audit)

    # ------------------------------------------------------------------
    # Stage 4: Feature engineering
    # ------------------------------------------------------------------
    df_featured = engineer_features(df_clean, config)

    # ------------------------------------------------------------------
    # Stage 5: Prepare feature matrix X and target y
    # ------------------------------------------------------------------
    X, y = prepare_features(df_featured, target_col)
    logger.info("Feature matrix: %s | Target positives: %.2f%%", X.shape, y.mean() * 100)

    # ------------------------------------------------------------------
    # Stage 6: Train / test split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(X, y, config)

    # ------------------------------------------------------------------
    # Stage 7: Build and fit preprocessor on training data only
    # ------------------------------------------------------------------
    preprocessor = build_preprocessor(config)
    preprocessor = fit_preprocessor(preprocessor, X_train)
    feature_names = get_feature_names(preprocessor)

    # ------------------------------------------------------------------
    # Stage 8: Build pipeline candidates and train all models
    # ------------------------------------------------------------------
    candidates = build_model_candidates(preprocessor, config)
    trained_results = train_all(candidates, X_train, y_train, config)

    # ------------------------------------------------------------------
    # Stage 9: Evaluate all models on held-out test set
    # ------------------------------------------------------------------
    all_metrics = evaluate_all(trained_results, X_test, y_test, config)

    # ------------------------------------------------------------------
    # Stage 10: Select champion model
    # ------------------------------------------------------------------
    best_name, best_pipeline, best_metrics = select_best_model(
        all_metrics, trained_results, config
    )

    # ------------------------------------------------------------------
    # Stage 11: Serialize artifacts
    # ------------------------------------------------------------------
    _save_artifacts(
        config=config,
        best_pipeline=best_pipeline,
        preprocessor=preprocessor,
        feature_names=feature_names,
        all_metrics=all_metrics,
        best_name=best_name,
    )

    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info(
        "PIPELINE COMPLETE in %.1fs | Champion: %s | ROC-AUC: %.4f",
        elapsed, best_name, best_metrics["roc_auc"],
    )
    logger.info("=" * 60)

    return {
        "champion_model": best_name,
        "champion_metrics": best_metrics,
        "all_metrics": all_metrics,
        "feature_count": len(feature_names),
        "elapsed_seconds": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _save_artifacts(
    config: dict,
    best_pipeline,
    preprocessor,
    feature_names: list,
    all_metrics: dict,
    best_name: str,
) -> None:
    """Persist all serialized model artifacts to disk."""
    serving_cfg = config["serving"]

    model_path = serving_cfg.get("model_path", "models/production/best_model.joblib")
    preprocessor_path = serving_cfg.get("preprocessor_path", "models/encoders/preprocessor.joblib")
    metrics_path = serving_cfg.get("metrics_path", "models/production/metrics.json")
    feature_names_path = serving_cfg.get("feature_names_path", "models/production/feature_names.json")

    # Champion model (full pipeline including preprocessor)
    save_artifact(best_pipeline, model_path)

    # Standalone preprocessor (for inspection and API validation)
    save_artifact(preprocessor, preprocessor_path)

    # Metrics report
    report = build_full_report(all_metrics, best_name, feature_names)
    save_json(report, metrics_path)

    # Feature names list
    save_json({"feature_names": feature_names, "count": len(feature_names)}, feature_names_path)

    logger.info(
        "Artifacts saved:\n  Model     → %s\n  Preprocessor → %s\n  Metrics   → %s\n  Features  → %s",
        model_path, preprocessor_path, metrics_path, feature_names_path,
    )
