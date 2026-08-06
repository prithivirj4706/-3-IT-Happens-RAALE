"""
docs/05-backend-schema.md §8.1 / FR-19: `complete` must never be reported
unless rows_processed + rows_failed == rows_total. `mark_complete()` is the
only function permitted to set that status, and it must refuse to if the
counts don't add up.
"""
import sqlite3

import pytest

from src import config
from src.store import db


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test_app.db"))
    db.apply_schema()
    yield


def test_mark_complete_rejects_mismatched_counts():
    db.create_job("j1", rows_received=100, rows_total=100, seed=42, column_mapping={})
    with pytest.raises(AssertionError):
        db.mark_complete("j1", rows_processed=90, rows_failed=5, rows_total=100,
                          model_version=1, promoted=True, reason=None, dataset_fingerprint="abc")


def test_mark_complete_accepts_matching_counts():
    db.create_job("j2", rows_received=100, rows_total=100, seed=42, column_mapping={})
    db.mark_complete("j2", rows_processed=95, rows_failed=5, rows_total=100,
                      model_version=1, promoted=True, reason=None, dataset_fingerprint="abc")
    job = db.get_job("j2")
    assert job["status"] == "complete"
    assert job["rows_processed"] + job["rows_failed"] == job["rows_total"]


def test_db_check_constraint_blocks_overcounting_at_the_row_level():
    db.create_job("j3", rows_received=10, rows_total=10, seed=42, column_mapping={})
    with pytest.raises(sqlite3.IntegrityError):
        db.update_progress("j3", rows_processed=8, rows_failed=8)  # 16 > 10


def test_mark_failed_does_not_require_matching_counts():
    db.create_job("j4", rows_received=100, rows_total=100, seed=42, column_mapping={})
    db.mark_failed("j4", "insufficient_valid_rows", rows_processed=20, rows_failed=5)
    job = db.get_job("j4")
    assert job["status"] == "failed"
    assert job["rows_processed"] + job["rows_failed"] < job["rows_total"]


def test_orphan_reaping_marks_stuck_jobs_failed():
    db.create_job("j5", rows_received=50, rows_total=50, seed=42, column_mapping={})
    db.set_training("j5", "cleaning")
    reaped = db.reap_orphans()
    assert reaped == 1
    job = db.get_job("j5")
    assert job["status"] == "failed"
    assert job["reason"] == "orphaned_on_restart"


def test_only_mark_complete_writes_status_complete_source_check():
    """A structural guard: mark_failed must never write status='complete'."""
    import inspect
    from src.store import db as db_module
    src = inspect.getsource(db_module.mark_failed)
    assert "complete" not in src
