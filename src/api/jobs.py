"""
The job runner — docs/00-end-to-end-workflow.md Decision D-1: a background
thread inside the api process, not a separate worker service or queue.
`max_workers=1` is what makes "one training job at a time" (docs/03-app-flow.md
§8) a property of the executor rather than something enforced by hand — the
409 check in the /train router is what stops a second job from even being
enqueued.
"""
import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.features import LeakageError, SCHEMA_VERSION
from src.features.bundle import save_bundle
from src.features.clean import RowError
from src.modeling.train import InsufficientDataError, run_training
from src.store import db, manifest
from src.store.loader import loader

logger = logging.getLogger("api.jobs")

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="training")


def submit_training_job(job_id: str, csv_bytes: bytes) -> None:
    _executor.submit(_run_job, job_id, csv_bytes)


def _run_job(job_id: str, csv_bytes: bytes) -> None:
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes))
    except Exception as e:
        db.mark_failed(job_id, "unparseable_csv", rows_processed=0, rows_failed=0)
        logger.warning("job %s: unparseable_csv: %s", job_id, e)
        return

    if len(df) == 0:
        # header-only CSV — handout §6.5 / docs/03-app-flow.md H2: this is a
        # legitimate 202 followed by an honest failure, not an intake rejection.
        db.mark_failed(job_id, "no_data_rows", rows_processed=0, rows_failed=0)
        logger.info("job %s: no_data_rows (header-only CSV)", job_id)
        return

    db.set_training(job_id, "cleaning")

    def on_progress(processed: int, failed: int, phase: str) -> None:
        db.update_progress(job_id, processed, failed, phase)

    try:
        result = run_training(df, progress_cb=on_progress)
    except InsufficientDataError as e:
        db.insert_row_errors(job_id, e.row_errors)
        db.mark_failed(job_id, e.reason, rows_processed=e.rows_processed, rows_failed=e.rows_failed)
        logger.info("job %s failed: %s", job_id, e.reason)
        return
    except LeakageError as e:
        # A denied column (an outcome variable that would leak the label, or
        # simply doesn't exist at inference time — docs/02-trd.md §6.4) was
        # present in the uploaded CSV. This is an expected, well-understood
        # rejection, not a crash — surface the real reason (which columns,
        # via the row-error mechanism so the UI's disclosure shows it)
        # instead of falling through to the generic "internal_error" path.
        job = db.get_job(job_id)
        rows_total = job["rows_total"] if job else 0
        db.insert_row_errors(job_id, [RowError(row_index=-1, reason="denylisted_columns_present",
                                                  raw_excerpt=str(e))])
        db.mark_failed(job_id, "denylisted_columns_present", rows_processed=0, rows_failed=rows_total)
        logger.info("job %s rejected: %s", job_id, e)
        return
    except Exception:
        logger.exception("job %s crashed", job_id)
        job = db.get_job(job_id)
        processed = job["rows_processed"] if job else 0
        rows_total = job["rows_total"] if job else processed
        db.mark_failed(job_id, "internal_error", rows_processed=processed,
                         rows_failed=rows_total - processed)
        return

    db.insert_row_errors(job_id, result.row_errors)

    version = manifest.next_version()
    store = Path(config.MODEL_STORE_PATH)
    store.mkdir(parents=True, exist_ok=True)
    model_file = f"model_v{version}.joblib"
    encoders_file = f"encoders_v{version}.joblib"
    metrics_file = f"metrics_v{version}.json"

    joblib.dump(result.model_blob, store / model_file)
    save_bundle(str(store / encoders_file), **result.encoder_bundle_kwargs)
    (store / metrics_file).write_text(json.dumps(result.metrics, indent=2))

    manifest.register_version(
        version=version,
        training_job_id=job_id,
        promoted=result.promoted,
        reason_not_promoted=result.reason_not_promoted,
        model_file=model_file,
        encoders_file=encoders_file,
        metrics_file=metrics_file,
        feature_schema_version=SCHEMA_VERSION,
    )
    db.insert_model_version(
        version=version, training_job_id=job_id, promoted=result.promoted,
        feature_schema_version=SCHEMA_VERSION,
        metrics_path=str(store / metrics_file), model_path=str(store / model_file),
        encoders_path=str(store / encoders_file),
    )

    db.mark_complete(
        job_id, rows_processed=result.rows_processed, rows_failed=result.rows_failed,
        rows_total=result.rows_received, model_version=version, promoted=result.promoted,
        reason=result.reason_not_promoted, dataset_fingerprint=result.dataset_fingerprint,
    )

    if result.promoted:
        loader.reload()
        logger.info("job %s: model v%s promoted", job_id, version)
    else:
        logger.info("job %s: model v%s written but not promoted (%s)",
                     job_id, version, result.reason_not_promoted)
