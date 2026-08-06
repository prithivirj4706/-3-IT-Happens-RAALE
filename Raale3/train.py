"""
train.py
CLI entry-point for the ML training pipeline.

Usage:
    python train.py
    python train.py --config config/config.yaml
"""

import argparse
import sys

from src.pipelines.train_pipeline import run_training_pipeline
from src.utils.logger import get_logger

logger = get_logger("train")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Content Trending Predictor — Training Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file (default: config/config.yaml)",
    )
    args = parser.parse_args()

    try:
        result = run_training_pipeline(config_path=args.config)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Champion Model : {result['champion_model']}")
        print(f"ROC-AUC        : {result['champion_metrics']['roc_auc']:.4f}")
        print(f"F1 Score       : {result['champion_metrics']['f1']:.4f}")
        print(f"Precision      : {result['champion_metrics']['precision']:.4f}")
        print(f"Recall         : {result['champion_metrics']['recall']:.4f}")
        print(f"Accuracy       : {result['champion_metrics']['accuracy']:.4f}")
        print(f"Feature Count  : {result['feature_count']}")
        print(f"Elapsed        : {result['elapsed_seconds']}s")
        print("=" * 60)
        print("\nArtifacts saved:")
        print("  models/production/best_model.joblib")
        print("  models/encoders/preprocessor.joblib")
        print("  models/production/metrics.json")
        print("  models/production/feature_names.json")

    except Exception as e:
        logger.exception("Training pipeline failed: %s", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
