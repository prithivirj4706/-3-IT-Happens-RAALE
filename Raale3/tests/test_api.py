"""
tests/test_api.py
API endpoint tests for the FastAPI serving layer.
"""

import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

VALID_PAYLOAD = {
    "title": "Inception",
    "genre": "Action|Thriller|Science Fiction",
    "tags": "dream|heist|layers|time|mind",
    "description": "A thief who enters the dreams of others.",
    "language": "en",
    "duration_minutes": 148,
    "upload_time": "2024-08-01T20:00:00Z",
}


class TestRootEndpoint:
    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_has_service_key(self):
        response = client.get("/")
        assert "service" in response.json()


class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200

    def test_health_has_required_keys(self):
        response = client.get("/api/v1/health")
        body = response.json()
        assert "status" in body
        assert "model_loaded" in body
        assert "version" in body


class TestPredictEndpoint:
    def test_predict_with_valid_payload(self):
        """If model is available, prediction should return 200."""
        response = client.post("/api/v1/predict", json=VALID_PAYLOAD)
        # Accept 200 (model loaded) or 503 (model not trained yet)
        assert response.status_code in [200, 503]

    def test_predict_response_structure_when_available(self):
        response = client.post("/api/v1/predict", json=VALID_PAYLOAD)
        if response.status_code == 200:
            body = response.json()
            # Core fields
            assert "prediction" in body
            assert "probability" in body
            assert "confidence" in body
            assert body["prediction"] in ["Trending", "Not Trending"]
            assert 0.0 <= body["probability"] <= 1.0
            assert body["confidence"] in ["High", "Medium", "Low"]
            # New enriched fields
            assert "trend_score" in body, "trend_score missing from response"
            assert "top_features" in body, "top_features missing from response"
            assert "recommendations" in body, "recommendations missing from response"
            assert isinstance(body["trend_score"], int)
            assert 0 <= body["trend_score"] <= 100
            assert isinstance(body["top_features"], list)
            assert isinstance(body["recommendations"], list)
            # Validate top_feature structure if any returned
            for feat in body["top_features"]:
                assert "feature" in feat
                assert "impact" in feat
                assert feat["impact"] in ["+", "-"]

    def test_predict_missing_title_returns_422(self):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "title"}
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422

    def test_predict_invalid_duration_returns_422(self):
        payload = {**VALID_PAYLOAD, "duration_minutes": -5}
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422
