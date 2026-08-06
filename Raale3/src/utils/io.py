"""
src/utils/io.py
File I/O helpers: YAML config loading, joblib persistence, JSON read/write.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Load and return the YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Configuration loaded from: %s", config_path)
    return config


def save_artifact(obj: Any, output_path: str) -> None:
    """
    Serialize a Python object to disk using joblib.

    Args:
        obj: Object to serialize (model, pipeline, etc.).
        output_path: Destination file path (.joblib).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Artifact saved: %s (%.2f KB)", output_path, path.stat().st_size / 1024)


def load_artifact(artifact_path: str) -> Any:
    """
    Deserialize a joblib artifact from disk.

    Args:
        artifact_path: Path to the .joblib file.

    Returns:
        Deserialized Python object.

    Raises:
        FileNotFoundError: If the artifact does not exist.
    """
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {artifact_path}")
    obj = joblib.load(path)
    logger.info("Artifact loaded from: %s", artifact_path)
    return obj


def save_json(data: dict, output_path: str) -> None:
    """
    Save a dictionary as a JSON file.

    Args:
        data: Dictionary to persist.
        output_path: Destination file path (.json).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info("JSON saved: %s", output_path)


def load_json(json_path: str) -> dict:
    """
    Load a JSON file into a dictionary.

    Args:
        json_path: Path to the JSON file.

    Returns:
        Parsed dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("JSON loaded from: %s", json_path)
    return data
