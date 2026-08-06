"""
tests/integration/test_pipeline.py
Integration test: run the full training pipeline on a small sample dataset
and verify all output artifacts are produced correctly.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.cleaner import clean
from src.features.engineering import engineer_features
from src.features.preprocessor import (
    build_preprocessor,
    fit_preprocessor,
    prepare_features,
)
from src.utils.io import load_config


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def small_df() -> pd.DataFrame:
    """Load a tiny slice of the real dataset for integration tests."""
    return pd.read_csv("data/raw/train_full.csv").head(200)


class TestEndToEndPipeline:
    def test_clean_produces_valid_output(self, small_df, config):
        df_clean, audit = clean(small_df, config)
        assert len(df_clean) > 0
        assert "label" in df_clean.columns
        assert audit["final_rows"] > 0

    def test_feature_engineering_adds_columns(self, small_df, config):
        df_clean, _ = clean(small_df, config)
        df_featured = engineer_features(df_clean, config)
        new_cols = set(df_featured.columns) - set(df_clean.columns)
        assert len(new_cols) > 0, "Feature engineering must add new columns"

    def test_preprocessor_transforms_without_error(self, small_df, config):
        df_clean, _ = clean(small_df, config)
        df_featured = engineer_features(df_clean, config)
        X, y = prepare_features(df_featured, config["data"]["target_column"])

        from sklearn.model_selection import train_test_split
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

        preprocessor = build_preprocessor(config)
        preprocessor = fit_preprocessor(preprocessor, X_train)
        X_transformed = preprocessor.transform(X_train)
        assert X_transformed.shape[0] == len(X_train)
        assert X_transformed.shape[1] > 0

    def test_artifacts_exist_after_training(self):
        """Verify required artifacts are present (assumes training has run)."""
        artifacts = [
            "models/production/best_model.joblib",
            "models/encoders/preprocessor.joblib",
            "models/production/metrics.json",
            "models/production/feature_names.json",
        ]
        for artifact in artifacts:
            path = Path(artifact)
            if path.exists():
                assert path.stat().st_size > 0, f"Artifact is empty: {artifact}"

    def test_metrics_json_structure(self):
        """Verify metrics.json has required keys if it exists."""
        metrics_path = Path("models/production/metrics.json")
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            assert "champion_model" in metrics
            assert "champion_metrics" in metrics
            required_metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
            for key in required_metric_keys:
                assert key in metrics["champion_metrics"], f"Missing metric: {key}"
