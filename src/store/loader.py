"""
Model loading + readiness gate — docs/02-trd.md §10. The process never
crash-loops waiting for a model: it starts, serves /health honestly, and
accepts /train. A failed load never replaces a working model (atomic swap).
"""
import json
import threading
from pathlib import Path

from src import config
from src.features import SCHEMA_VERSION as RUNNING_SCHEMA_VERSION
from src.features.bundle import load_bundle
from src.modeling.inference import canary_row, featurize_one
from src.store import manifest

import joblib


class ModelState:
    def __init__(self):
        self.version: int | None = None
        self.model = None
        self.raw_model = None
        self.bundle: dict | None = None
        self.metrics: dict | None = None
        self.status: str = "degraded"
        self.reason: str | None = "no_model_loaded"


class ModelLoader:
    def __init__(self):
        self._lock = threading.Lock()
        self._state = ModelState()

    def get_state(self) -> ModelState:
        with self._lock:
            return self._state

    def reload(self) -> ModelState:
        """Attempt to load the manifest's current version. Swap only on full success."""
        entry = manifest.current_version_entry()
        if entry is None:
            new_state = ModelState()
            new_state.reason = "no_model_loaded"
            with self._lock:
                self._state = new_state
            return new_state

        try:
            store = Path(config.MODEL_STORE_PATH)
            model_path = store / entry["model_file"]
            encoders_path = store / entry["encoders_file"]
            metrics_path = store / entry["metrics_file"]

            model_blob = joblib.load(model_path)
            bundle = load_bundle(str(encoders_path))
            metrics = json.loads(metrics_path.read_text())

            if bundle["schema_version"] != RUNNING_SCHEMA_VERSION:
                raise ValueError(
                    f"encoder bundle schema_version={bundle['schema_version']} "
                    f"!= running SCHEMA_VERSION={RUNNING_SCHEMA_VERSION}"
                )

            gate = metrics.get("promotion_gate", {})
            if not gate.get("passed", False):
                raise ValueError("metrics_below_gate")

            model = model_blob["model"]
            # canary — must score without raising
            x, _, _, _, _ = featurize_one(canary_row(), bundle, config.NEIGHBOUR_K, config.MIN_NEIGHBOUR_SIM)
            _ = model.predict_proba(x)

            new_state = ModelState()
            new_state.version = entry["version"]
            new_state.model = model
            new_state.raw_model = model_blob.get("raw_model")
            new_state.bundle = bundle
            new_state.metrics = metrics
            new_state.status = "ok"
            new_state.reason = None
            with self._lock:
                self._state = new_state
            return new_state

        except FileNotFoundError:
            new_state = ModelState()
            new_state.reason = "model_load_failed"
            with self._lock:
                self._state = new_state
            return new_state
        except ValueError as e:
            new_state = ModelState()
            new_state.reason = "feature_schema_mismatch" if "schema_version" in str(e) else \
                ("metrics_below_gate" if "metrics_below_gate" in str(e) else "model_load_failed")
            with self._lock:
                self._state = new_state
            return new_state
        except Exception:
            new_state = ModelState()
            new_state.reason = "canary_failed"
            with self._lock:
                self._state = new_state
            return new_state


loader = ModelLoader()
