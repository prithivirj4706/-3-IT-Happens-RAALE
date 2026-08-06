"""
TMDB enrichment client — docs/02-trd.md §11. Optional, never on the
/predict critical path. Failure behaviour is always: log, mark unused,
fall back to metadata-only features. Never raises into the request path.
"""
import logging
import random
import threading
import time

import httpx

from src import config
from src.enrichment import cache

logger = logging.getLogger("api.enrichment")

BASE_URL = "https://api.themoviedb.org/3"
CIRCUIT_FAILURE_THRESHOLD = 5
CIRCUIT_OPEN_SECONDS = 60


class _CircuitBreaker:
    def __init__(self):
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._open_until = 0.0

    def is_open(self) -> bool:
        with self._lock:
            return time.time() < self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._open_until = 0.0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD:
                self._open_until = time.time() + CIRCUIT_OPEN_SECONDS


_breaker = _CircuitBreaker()


def is_connected() -> bool:
    """Lightweight state check for /health — never makes a live network call."""
    return bool(config.TMDB_API_KEY) and not _breaker.is_open()


def fetch_movie(tmdb_id: str) -> dict | None:
    """
    Returns cached/fetched TMDB metadata for a movie id, or None if
    enrichment is disabled, the circuit is open, or every retry failed.
    Never raises.
    """
    if not config.ENRICHMENT_ENABLED or not config.TMDB_API_KEY:
        return None

    cached = cache.get("tmdb_movie", tmdb_id)
    if cached is not None:
        return cached

    if _breaker.is_open():
        return None

    url = f"{BASE_URL}/movie/{tmdb_id}"
    params = {"api_key": config.TMDB_API_KEY, "language": "en-US"}

    for attempt in range(3):
        try:
            resp = httpx.get(url, params=params, timeout=config.ENRICHMENT_TIMEOUT_S)
            if resp.status_code == 200:
                data = resp.json()
                _breaker.record_success()
                cache.put("tmdb_movie", tmdb_id, data)
                return data
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep((2 ** attempt) * 0.2 + random.uniform(0, 0.1))
                continue
            _breaker.record_failure()
            return None
        except httpx.TimeoutException:
            if attempt < 2:
                time.sleep((2 ** attempt) * 0.2 + random.uniform(0, 0.1))
                continue
            _breaker.record_failure()
            logger.info("tmdb fetch timed out for id=%s after retries", tmdb_id)
            return None
        except httpx.HTTPError as e:
            _breaker.record_failure()
            logger.info("tmdb fetch failed for id=%s: %s", tmdb_id, e)
            return None

    return None
