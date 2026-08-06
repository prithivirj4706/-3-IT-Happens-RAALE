"""docs/02-trd.md §6.4 / §15: a denylisted column must never reach the
feature pipeline — enforced by a raise, not by convention."""
import pandas as pd
import pytest

from src.features import LeakageError, assert_no_denylisted_columns, FEATURE_DENYLIST
from src.modeling.train import run_training


def test_assert_no_denylisted_columns_raises():
    with pytest.raises(LeakageError):
        assert_no_denylisted_columns(["title", "genre", "views"])


def test_assert_no_denylisted_columns_case_insensitive():
    with pytest.raises(LeakageError):
        assert_no_denylisted_columns(["Title", "VOTE_COUNT"])


def test_assert_no_denylisted_columns_passes_clean_columns():
    assert_no_denylisted_columns(["title", "genre", "duration_minutes", "upload_time", "language"])


def test_every_denylisted_name_is_actually_denied():
    for name in FEATURE_DENYLIST:
        with pytest.raises(LeakageError):
            assert_no_denylisted_columns(["title", name])


def test_run_training_rejects_denylisted_column(train_medium_df):
    poisoned = train_medium_df.copy()
    poisoned["views"] = 1000
    with pytest.raises(LeakageError):
        run_training(poisoned)
