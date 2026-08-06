"""
On-disk enrichment cache — docs/02-trd.md §11. Keyed (source, natural_key),
24h TTL, survives restart. Training reads cache-only unless explicitly
re-fetched, so a live API returning different values on a retrain can never
break reproducibility (docs/02-trd.md §5).
"""
import hashlib
import json
import time
from pathlib import Path

from src import config

TTL_SECONDS = 24 * 3600


def _cache_path(source: str, natural_key: str) -> Path:
    digest = hashlib.sha256(f"{source}:{natural_key}".encode()).hexdigest()
    return Path(config.CACHE_PATH) / source / f"{digest}.json"


def get(source: str, natural_key: str) -> dict | None:
    path = _cache_path(source, natural_key)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    if time.time() - payload.get("cached_at", 0) > TTL_SECONDS:
        return None
    return payload.get("data")


def put(source: str, natural_key: str, data: dict) -> None:
    path = _cache_path(source, natural_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cached_at": time.time(), "data": data}))
