"""
api/router.py
FastAPI router — v2 enriched prediction endpoints.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, status

from api.schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from src.pipelines.predict_pipeline import predict
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """Returns service status and whether the model artifact exists on disk."""
    model_path = Path("models/production/best_model.joblib")
    model_loaded = model_path.exists()
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0",
    )


# ---------------------------------------------------------------------------
# Single prediction — enriched v2 response
# ---------------------------------------------------------------------------

@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict trending probability with XAI and recommendations",
    tags=["Prediction"],
    responses={
        422: {"model": ErrorResponse, "description": "Validation error"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def predict_endpoint(request: PredictRequest) -> PredictResponse:
    """
    Accept content metadata and return a fully enriched prediction payload.

    **Response fields:**
    - **prediction** — "Trending" or "Not Trending"
    - **probability** — Raw model probability in [0, 1]
    - **trend_score** — Integer score 0–100 (probability × 100)
    - **confidence** — "High" (≥0.80), "Medium" (0.60–0.80), "Low" (<0.60)
    - **top_features** — Top 5 feature attributions with impact direction
    - **recommendations** — Actionable content improvement suggestions (empty when Trending)
    - **model_input** — Sanitized request echo for audit
    """
    try:
        result = predict(request.model_dump())
        return PredictResponse(**result)
    except FileNotFoundError as exc:
        logger.error("Model artifact not found: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not ready — run the training pipeline first. ({exc})",
        )
    except ValueError as exc:
        logger.warning("Input validation error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected error during prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {exc}",
        )
