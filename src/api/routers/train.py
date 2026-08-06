"""POST /train — docs/03-app-flow.md §5.1."""
import io
import uuid

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from src import config
from src.api.jobs import submit_training_job
from src.api.schemas import TrainResponse
from src.features.schema import apply_column_mapping
from src.store import db

router = APIRouter()


@router.post("/train", response_model=TrainResponse, status_code=202)
async def train(file: UploadFile = File(...)):
    in_progress = db.any_job_in_progress()
    if in_progress:
        return JSONResponse(
            status_code=409,
            content={"error": "job_in_progress", "job_id": in_progress},
        )

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail={"error": "empty_file"})

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail={"error": "unparseable_csv", "detail": str(e)},
        )

    column_mapping = apply_column_mapping(list(df.columns))
    job_id = uuid.uuid4().hex[:12]
    rows_received = len(df)

    db.create_job(job_id, rows_received=rows_received, rows_total=rows_received,
                   seed=config.SEED, column_mapping=column_mapping)

    submit_training_job(job_id, raw)

    return TrainResponse(
        job_id=job_id,
        rows_received=rows_received,
        status="queued",
        column_mapping_applied=column_mapping,
        seed=config.SEED,
    )
