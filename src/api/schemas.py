"""
Request/response shapes — docs/03-app-flow.md §5. Handout Part 4's literal
fields are never renamed, retyped, or omitted; everything else is additive.
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    genre: str | list[str]
    duration_minutes: float = Field(gt=0, le=100_000)
    upload_time: str
    language: str
    tags: list[str] = Field(default_factory=list, max_length=100)
    description: str = ""

    @field_validator("upload_time")
    @classmethod
    def _validate_upload_time(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError("expected ISO-8601 datetime, e.g. 2026-08-06T18:30:00Z")
        return v

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, v: list[str]) -> list[str]:
        for t in v:
            if len(t) > 100:
                raise ValueError("each tag must be <= 100 chars")
        return v


class PredictResponse(BaseModel):
    trending_probability: float
    predicted_label: Literal["trending", "not_trending", "uncertain", "unknown"]
    model_version: str | None
    top_features: list[str]
    grounded: bool
    ungrounded_reason: str | None = None
    detail: str | None = None
    threshold: float | None = None
    metrics_summary: dict | None = None
    neighbour_summary: dict | None = None
    oov_report: dict | None = None
    enrichment_used: bool = False
    request_id: str
    latency_ms: float


class TrainResponse(BaseModel):
    job_id: str
    rows_received: int
    status: Literal["queued"]
    column_mapping_applied: dict[str, str] | None = None
    seed: int | None = None


class StatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "training", "complete", "failed"]
    rows_total: int
    rows_processed: int
    rows_failed: int
    phase: str | None = None
    started_at: str | None = None
    elapsed_s: float | None = None
    model_version: int | None = None
    promoted: bool | None = None
    reason: str | None = None
    row_error_sample: list[dict] = Field(default_factory=list)
    dataset_fingerprint: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    enrichment_api_connected: bool | None
    reason: str | None = None
    model_version: int | None = None
    feature_schema_version: int | None = None
    uptime_s: float


class NeighbourOut(BaseModel):
    title: str
    similarity: float
    trended: bool
    genre: str
    language: str


class SimilarResponse(BaseModel):
    k: int
    neighbour_trending_rate: float
    max_similarity: float
    model_version: int | None
    neighbours: list[NeighbourOut]


class ModelVersionOut(BaseModel):
    version: int
    created_at: str
    promoted: bool
    is_current: bool
    test_roc_auc: float | None = None
    test_pr_auc: float | None = None
    feature_set: str | None = None


class ErrorEnvelope(BaseModel):
    error: str
    detail: str | None = None
    fields: dict[str, str] | None = None
    request_id: str | None = None
