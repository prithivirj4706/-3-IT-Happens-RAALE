"""
tests/unit/test_predict_pipeline.py
Unit tests for the prediction pipeline.
"""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np


class TestGetConfidenceTier:
    """Test confidence tier mapping logic — new thresholds: ≥0.80 High, 0.60 Medium, <0.60 Low."""

    def test_high_confidence_above_080(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.90) == "High"

    def test_high_confidence_below_020(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.05) == "High"

    def test_medium_confidence_between_060_and_080(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.70) == "Medium"

    def test_medium_confidence_between_040_and_060(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        # 0.40–0.60 maps to Medium on the non-trending side
        assert _get_confidence_tier(0.35) == "Medium"

    def test_low_confidence_near_050(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.50) == "Low"

    def test_boundary_exactly_080_is_high(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.80) == "High"

    def test_boundary_exactly_060_is_medium(self):
        from src.pipelines.predict_pipeline import _get_confidence_tier
        assert _get_confidence_tier(0.60) == "Medium"


class TestValidateInput:
    """Test input validation logic."""

    def test_valid_input_passes(self):
        from src.pipelines.predict_pipeline import _validate_input
        data = {"title": "Test Movie", "genre": "Action", "language": "en", "duration_minutes": 90}
        # Should not raise
        _validate_input(data)

    def test_missing_title_raises(self):
        from src.pipelines.predict_pipeline import _validate_input
        data = {"genre": "Action", "language": "en", "duration_minutes": 90}
        with pytest.raises(ValueError, match="title"):
            _validate_input(data)

    def test_missing_multiple_fields_raises(self):
        from src.pipelines.predict_pipeline import _validate_input
        data = {}
        with pytest.raises(ValueError):
            _validate_input(data)
