"""
src/pipelines/__init__.py
"""
from src.pipelines.train_pipeline import run_training_pipeline
from src.pipelines.predict_pipeline import predict, predict_batch

__all__ = ["run_training_pipeline", "predict", "predict_batch"]
