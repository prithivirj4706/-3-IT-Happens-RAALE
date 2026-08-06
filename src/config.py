"""
Config surface. Every value here is an environment variable with a default
suitable for the hackathon dataset scale — see docs/05-backend-schema.md §9.
Non-secret values are echoed by GET /metrics; TMDB_API_KEY never is.
"""
import os
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


SEED: int = _int("SEED", 42)
SPLIT_SALT: str = os.environ.get("SPLIT_SALT", "raale3-v1")

MIN_TRAIN_ROWS: int = _int("MIN_TRAIN_ROWS", 50)
MIN_ROC_AUC: float = _float("MIN_ROC_AUC", 0.60)
MIN_PR_AUC_LIFT: float = _float("MIN_PR_AUC_LIFT", 1.2)

OOV_MAX: float = _float("OOV_MAX", 0.5)
MIN_NEIGHBOUR_SIM: float = _float("MIN_NEIGHBOUR_SIM", 0.10)
ABSTAIN_BAND: float = _float("ABSTAIN_BAND", 0.05)
PRECISION_FLOOR: float = _float("PRECISION_FLOOR", 0.30)
NEIGHBOUR_K: int = _int("NEIGHBOUR_K", 10)

THRESHOLD_MODE: str = os.environ.get("THRESHOLD_MODE", "f1_max")  # or "precision_floor"

TMDB_API_KEY: str | None = os.environ.get("TMDB_API_KEY") or None
ENRICHMENT_ENABLED: bool = _bool("ENRICHMENT_ENABLED", False)
ENRICHMENT_TIMEOUT_S: float = _float("ENRICHMENT_TIMEOUT_S", 2.0)

# Comma-separated list; defaults cover the UI opened as either localhost or
# 127.0.0.1 (browsers treat those as distinct origins for CORS).
CORS_ALLOW_ORIGINS: list[str] = [
    o.strip() for o in os.environ.get(
        "CORS_ALLOW_ORIGIN", "http://localhost:8080,http://127.0.0.1:8080"
    ).split(",") if o.strip()
]

DB_PATH: str = os.environ.get("DB_PATH", str(Path(__file__).resolve().parent.parent / "state" / "app.db"))
MODEL_STORE_PATH: str = os.environ.get("MODEL_STORE_PATH", str(Path(__file__).resolve().parent.parent / "models"))
DATA_PATH: str = os.environ.get("DATA_PATH", str(Path(__file__).resolve().parent.parent / "data"))
CACHE_PATH: str = os.environ.get("CACHE_PATH", str(Path(__file__).resolve().parent.parent / "cache"))

MAX_PREDICTIONS_LOGGED: int = _int("MAX_PREDICTIONS_LOGGED", 10_000)


def non_secret_snapshot() -> dict:
    """Everything /metrics is allowed to echo. TMDB_API_KEY is deliberately excluded."""
    return {
        "seed": SEED,
        "split_salt": SPLIT_SALT,
        "min_train_rows": MIN_TRAIN_ROWS,
        "min_roc_auc": MIN_ROC_AUC,
        "min_pr_auc_lift": MIN_PR_AUC_LIFT,
        "oov_max": OOV_MAX,
        "min_neighbour_sim": MIN_NEIGHBOUR_SIM,
        "abstain_band": ABSTAIN_BAND,
        "precision_floor": PRECISION_FLOOR,
        "neighbour_k": NEIGHBOUR_K,
        "threshold_mode": THRESHOLD_MODE,
        "enrichment_enabled": ENRICHMENT_ENABLED,
    }
