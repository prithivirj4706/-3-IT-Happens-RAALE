"""
api/schemas.py
Pydantic v2 request/response schemas for the FastAPI serving layer.
v2 — enriched PredictResponse with trend_score, top_features, recommendations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Incoming prediction payload schema."""

    title: str = Field(..., min_length=1, description="Content title")
    genre: str = Field(default="", description="Pipe-delimited genre list (e.g. 'Action|Drama')")
    tags: str = Field(default="", description="Pipe-delimited keyword tags")
    description: str = Field(default="", description="Content synopsis or overview")
    language: str = Field(default="en", description="ISO 639-1 language code")
    duration_minutes: float = Field(
        default=90.0, ge=1.0, le=600.0, description="Content duration in minutes"
    )
    upload_time: Optional[str] = Field(
        default=None,
        description="ISO-8601 upload timestamp (e.g. '2024-08-01T14:30:00Z')"
    )

    @field_validator("duration_minutes")
    @classmethod
    def duration_must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("duration_minutes must be greater than 0")
        return v

    model_config = {"json_schema_extra": {
        "example": {
            "title": "Inception",
            "genre": "Action|Thriller|Science Fiction",
            "tags": "dream|heist|layers|time|mind",
            "description": "A thief who enters the dreams of others to steal secrets from the subconscious.",
            "language": "en",
            "duration_minutes": 148,
            "upload_time": "2024-08-01T20:00:00Z",
        }
    }}


class TopFeature(BaseModel):
    """A single feature attribution entry."""

    feature: str = Field(..., description="Human-readable feature name")
    impact: str = Field(..., description="'+' = pushes toward Trending, '-' = pushes away")


class PredictResponse(BaseModel):
    """
    Outgoing enriched prediction response schema.

    Fields:
      prediction      — "Trending" or "Not Trending"
      probability     — Raw model probability in [0, 1]
      trend_score     — Integer score 0–100 (probability × 100)
      confidence      — "High" (≥0.80 or ≤0.20), "Medium" (0.60–0.80 or 0.20–0.40), "Low"
      top_features    — Top 5 contributing feature attributions with impact direction
      recommendations — Actionable improvement tips (empty when prediction is Trending)
      model_input     — Sanitized input echoed for audit / debugging
    """

    prediction:      str               = Field(...,  description="'Trending' or 'Not Trending'")
    probability:     float             = Field(...,  ge=0.0, le=1.0, description="Model probability score")
    trend_score:     int               = Field(...,  ge=0, le=100,   description="Trend score (0–100)")
    confidence:      str               = Field(...,  description="'High', 'Medium', or 'Low'")
    top_features:    List[TopFeature]  = Field(default_factory=list, description="Top feature attributions")
    recommendations: List[str]         = Field(default_factory=list, description="Data-driven improvement tips")
    model_input:     Dict[str, Any]    = Field(...,  description="Sanitized input echoed for audit")

    model_config = {"json_schema_extra": {
        "example": {
            "prediction": "Trending",
            "probability": 0.87,
            "trend_score": 87,
            "confidence": "High",
            "top_features": [
                {"feature": 'Keyword: "dream"', "impact": "+"},
                {"feature": "English language content", "impact": "+"},
                {"feature": "Content duration", "impact": "+"},
                {"feature": "Genre", "impact": "+"},
                {"feature": "Upload hour (cyclical)", "impact": "-"},
            ],
            "recommendations": [],
            "model_input": {
                "title": "Inception",
                "genre": "Action|Thriller|Science Fiction",
                "tags": "dream|heist|layers|time|mind",
                "description": "A thief who enters the dreams of others.",
                "language": "en",
                "duration_minutes": 148,
                "upload_time": "2024-08-01T20:00:00Z",
            },
        }
    }}


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    """Generic error response schema."""

    error: str
    detail: str
