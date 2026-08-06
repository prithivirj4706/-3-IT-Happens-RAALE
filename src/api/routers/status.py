"""GET /status — docs/03-app-flow.md §5.2."""
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query

from src.api.schemas import StatusResponse
from src.store import db

router = APIRouter()


@router.get("/status", response_model=StatusResponse)
def status(job_id: str = Query(...)):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"error": "unknown_job"})

    started = datetime.fromisoformat(job["started_at"])
    now = datetime.now(timezone.utc)
    elapsed = (now - started).total_seconds()

    return StatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        rows_total=job["rows_total"],
        rows_processed=job["rows_processed"],
        rows_failed=job["rows_failed"],
        phase=job["phase"],
        started_at=job["started_at"],
        elapsed_s=elapsed,
        model_version=job["model_version"],
        promoted=bool(job["promoted"]) if job["promoted"] is not None else None,
        reason=job["reason"],
        row_error_sample=job["row_error_sample"],
        dataset_fingerprint=job.get("dataset_fingerprint"),
    )
