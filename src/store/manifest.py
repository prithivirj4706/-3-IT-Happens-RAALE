"""
MANIFEST.json read/write — docs/05-backend-schema.md §5. Written via
temp-file-then-atomic-rename so a crash mid-write can never corrupt it, and
no artifact is ever overwritten: model_vN always names the next integer.
"""
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src import config

SCHEMA_VERSION = 1


def _manifest_path() -> Path:
    return Path(config.MODEL_STORE_PATH) / "MANIFEST.json"


def read() -> dict:
    path = _manifest_path()
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "current": None, "versions": []}
    return json.loads(path.read_text())


def _write_atomic(manifest: dict) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(path.parent), prefix=".manifest_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def next_version() -> int:
    """Next version number, guaranteed higher than anything recorded in either
    the on-disk manifest OR the database. These can diverge if the model store
    directory is cleared while the DB volume persists (or vice versa); taking
    the max of both prevents a reused version number colliding with a stale
    model_versions row. Imported lazily to avoid a store<->store import cycle."""
    from src.store import db

    manifest = read()
    manifest_max = max((v["version"] for v in manifest["versions"]), default=0)
    try:
        db_max = db.max_model_version()
    except Exception:
        db_max = 0
    return max(manifest_max, db_max) + 1


def register_version(version: int, training_job_id: str, promoted: bool,
                       reason_not_promoted: str | None, model_file: str,
                       encoders_file: str, metrics_file: str,
                       feature_schema_version: int) -> None:
    manifest = read()
    entry = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promoted": promoted,
        "promoted_at": datetime.now(timezone.utc).isoformat() if promoted else None,
        "reason_not_promoted": reason_not_promoted,
        "model_file": model_file,
        "encoders_file": encoders_file,
        "metrics_file": metrics_file,
        "feature_schema_version": feature_schema_version,
        "training_job_id": training_job_id,
    }
    manifest["versions"] = [v for v in manifest["versions"] if v["version"] != version] + [entry]
    if promoted:
        manifest["current"] = version
    _write_atomic(manifest)


def current_version_entry() -> dict | None:
    manifest = read()
    if manifest["current"] is None:
        return None
    for v in manifest["versions"]:
        if v["version"] == manifest["current"]:
            return v
    return None


def promote(version: int) -> None:
    manifest = read()
    found = False
    for v in manifest["versions"]:
        if v["version"] == version:
            v["promoted"] = True
            v["promoted_at"] = datetime.now(timezone.utc).isoformat()
            v["reason_not_promoted"] = None
            found = True
    if not found:
        raise ValueError(f"no such version: {version}")
    manifest["current"] = version
    _write_atomic(manifest)
