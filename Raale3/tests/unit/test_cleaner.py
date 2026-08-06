"""
tests/unit/test_cleaner.py
Unit tests for the data cleaning module.
"""

import pandas as pd
import pytest

from src.data.cleaner import clean, _normalize_pipe_field


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_config() -> dict:
    return {
        "data": {
            "target_column": "label",
            "text_columns": ["title", "description", "tags", "genre"],
            "datetime_columns": ["upload_time"],
            "drop_columns": ["id"],
        },
        "features": {
            "duration_bins": [0, 30, 60, 90, 120, 999],
            "duration_labels": ["very_short", "short", "medium", "long", "very_long"],
        },
    }


@pytest.fixture
def sample_df() -> pd.DataFrame:
    base = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "title": ["Movie A", "Movie B", None, "Movie D"],
        "genre": ["Action|Drama", None, "Comedy", "Horror"],
        "duration_minutes": [90, -10, None, 120],
        "upload_time": [
            "2024-01-01T10:00:00Z",
            "2024-02-01T08:00:00Z",
            "not-a-date",
            "2024-03-01T12:00:00Z",
        ],
        "language": ["en", "fr", None, "de"],
        "tags": ["action|hero", None, "funny", "scary|dark"],
        "description": ["Desc A", "Desc B", "Desc C", None],
        "label": [1, 0, 1, 0],
    })
    # Append a true duplicate of row 0 so deduplication can detect it
    duplicate_row = base.iloc[[0]].copy()
    return pd.concat([base, duplicate_row], ignore_index=True)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNormalizePipeField:
    def test_none_returns_empty(self):
        assert _normalize_pipe_field(None) == ""

    def test_empty_string_returns_empty(self):
        assert _normalize_pipe_field("") == ""

    def test_normalizes_tokens(self):
        result = _normalize_pipe_field("Action|Science Fiction")
        assert "sciencefiction" in result

    def test_lowercases_tokens(self):
        result = _normalize_pipe_field("DRAMA|COMEDY")
        assert result == "drama|comedy"


class TestClean:
    def test_deduplication(self, sample_df, minimal_config):
        df_clean, audit = clean(sample_df, minimal_config)
        assert audit["duplicates_removed"] >= 1

    def test_text_null_imputation(self, sample_df, minimal_config):
        df_clean, audit = clean(sample_df, minimal_config)
        # After cleaning, text columns should have no NaN
        for col in ["title", "description", "tags", "genre"]:
            if col in df_clean.columns:
                assert df_clean[col].isna().sum() == 0

    def test_negative_duration_removed(self, sample_df, minimal_config):
        df_clean, audit = clean(sample_df, minimal_config)
        assert (df_clean["duration_minutes"] > 0).all()

    def test_drop_columns(self, sample_df, minimal_config):
        df_clean, _ = clean(sample_df, minimal_config)
        assert "id" not in df_clean.columns

    def test_output_has_label_column(self, sample_df, minimal_config):
        df_clean, _ = clean(sample_df, minimal_config)
        assert "label" in df_clean.columns

    def test_audit_keys_present(self, sample_df, minimal_config):
        _, audit = clean(sample_df, minimal_config)
        required_keys = ["initial_rows", "duplicates_removed", "final_rows"]
        for key in required_keys:
            assert key in audit
