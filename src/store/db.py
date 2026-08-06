"""
SQLite access layer — docs/05-backend-schema.md §8. One short-lived
connection per operation (WAL mode makes this cheap and safe across the
API's request threads and the single training worker thread).

`mark_complete()` is the ONLY function permitted to set status='complete',
and it asserts the row-count honesty invariant before doing so — see
docs/05-backend-schema.md §8.1. No other code path may write that status.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src import config

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection():
    Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def apply_schema() -> None:
    with get_connection() as conn:
        conn.executescript(_SCHEMA_PATH.read_text())


def reap_orphans() -> int:
    """Run on every process start — docs/05-backend-schema.md §8.2."""
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE training_jobs SET status='failed', reason='orphaned_on_restart', "
            "finished_at=? WHERE status IN ('queued','training')",
            (_now(),),
        )
        return cur.rowcount


def create_job(job_id: str, rows_received: int, rows_total: int, seed: int,
               column_mapping: dict) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO training_jobs "
            "(job_id, status, phase, rows_received, rows_total, rows_processed, rows_failed, "
            " seed, column_mapping, started_at) VALUES (?,?,?,?,?,0,0,?,?,?)",
            (job_id, "queued", "queued", rows_received, rows_total, seed,
             json.dumps(column_mapping), _now()),
        )


def set_training(job_id: str, phase: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE training_jobs SET status='training', phase=? WHERE job_id=?", (phase, job_id))


def update_progress(job_id: str, rows_processed: int, rows_failed: int, phase: str | None = None) -> None:
    with get_connection() as conn:
        if phase is not None:
            conn.execute(
                "UPDATE training_jobs SET rows_processed=?, rows_failed=?, phase=? WHERE job_id=?",
                (rows_processed, rows_failed, phase, job_id),
            )
        else:
            conn.execute(
                "UPDATE training_jobs SET rows_processed=?, rows_failed=? WHERE job_id=?",
                (rows_processed, rows_failed, job_id),
            )


def mark_failed(job_id: str, reason: str, rows_processed: int | None = None,
                 rows_failed: int | None = None) -> None:
    with get_connection() as conn:
        if rows_processed is not None:
            conn.execute(
                "UPDATE training_jobs SET status='failed', reason=?, rows_processed=?, "
                "rows_failed=?, finished_at=? WHERE job_id=?",
                (reason, rows_processed, rows_failed, _now(), job_id),
            )
        else:
            conn.execute(
                "UPDATE training_jobs SET status='failed', reason=?, finished_at=? WHERE job_id=?",
                (reason, _now(), job_id),
            )


def mark_complete(job_id: str, rows_processed: int, rows_failed: int, rows_total: int,
                   model_version: int | None, promoted: bool, reason: str | None,
                   dataset_fingerprint: str | None) -> None:
    if rows_processed + rows_failed != rows_total:
        raise AssertionError(
            f"row-count honesty violated for {job_id}: "
            f"{rows_processed} + {rows_failed} != {rows_total}"
        )
    with get_connection() as conn:
        conn.execute(
            "UPDATE training_jobs SET status='complete', rows_processed=?, rows_failed=?, "
            "model_version=?, promoted=?, reason=?, dataset_fingerprint=?, phase='done', "
            "finished_at=? WHERE job_id=?",
            (rows_processed, rows_failed, model_version, int(promoted), reason,
             dataset_fingerprint, _now(), job_id),
        )


def insert_row_errors(job_id: str, errors: list) -> None:
    if not errors:
        return
    with get_connection() as conn:
        conn.executemany(
            "INSERT INTO row_errors (job_id, row_index, reason, raw_excerpt) VALUES (?,?,?,?)",
            [(job_id, e.row_index, e.reason, e.raw_excerpt) for e in errors],
        )


def get_job(job_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        job = dict(row)
        errs = conn.execute(
            "SELECT row_index, reason, raw_excerpt FROM row_errors WHERE job_id=? LIMIT 10",
            (job_id,),
        ).fetchall()
        job["row_error_sample"] = [dict(e) for e in errs]
        return job


def any_job_in_progress() -> str | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT job_id FROM training_jobs WHERE status IN ('queued','training') LIMIT 1"
        ).fetchone()
        return row["job_id"] if row else None


def insert_model_version(version: int, training_job_id: str, promoted: bool,
                          feature_schema_version: int, metrics_path: str, model_path: str,
                          encoders_path: str) -> None:
    # INSERT OR REPLACE, so a version number reused after the model-store files
    # were cleared out-of-band (but the DB persisted) overwrites the stale row
    # instead of raising a PRIMARY KEY conflict. next_version() already guards
    # against reuse under normal operation; this is the belt-and-suspenders.
    with get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO model_versions (version, training_job_id, created_at, promoted, "
            "promoted_at, feature_schema_version, metrics_path, model_path, encoders_path) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (version, training_job_id, _now(), int(promoted), _now() if promoted else None,
             feature_schema_version, metrics_path, model_path, encoders_path),
        )


def max_model_version() -> int:
    """Highest version ever recorded in the DB (0 if none). Used by
    manifest.next_version() so a new version never collides with a persisted
    DB row even if the on-disk model store was cleared independently."""
    with get_connection() as conn:
        row = conn.execute("SELECT MAX(version) AS m FROM model_versions").fetchone()
        return row["m"] or 0


def list_model_versions() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY version DESC").fetchall()
        return [dict(r) for r in rows]


def log_prediction(request_id: str, model_version: int | None, input_hash: str,
                    trending_probability: float | None, predicted_label: str,
                    grounded: bool, ungrounded_reason: str | None, latency_ms: float) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO predictions (request_id, created_at, model_version, input_hash, "
            "trending_probability, predicted_label, grounded, ungrounded_reason, latency_ms) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (request_id, _now(), model_version, input_hash, trending_probability,
             predicted_label, int(grounded), ungrounded_reason, latency_ms),
        )
        count = conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]
        if count > config.MAX_PREDICTIONS_LOGGED:
            conn.execute(
                "DELETE FROM predictions WHERE id IN ("
                " SELECT id FROM predictions ORDER BY id ASC LIMIT ?)",
                (count - config.MAX_PREDICTIONS_LOGGED,),
            )
