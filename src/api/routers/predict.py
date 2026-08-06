"""
POST /predict — docs/03-app-flow.md §5.4 and docs/02-trd.md §8. The
grounding rules are evaluated in order; the first match sets
ungrounded_reason. A well-formed request always gets a 200 — "I don't know"
is a successful answer, not an error (docs/03-app-flow.md Decision F-2).
"""
import hashlib
import time
import uuid

import pandas as pd
from fastapi import APIRouter, Request

from src import config
from src.api.schemas import PredictRequest, PredictResponse
from src.modeling.explain import top_features
from src.modeling.inference import featurize_one
from src.store import db
from src.store.loader import loader

router = APIRouter()


def _to_row(req: PredictRequest) -> dict:
    if isinstance(req.genre, list):
        genre_tokens = [g.strip().lower() for g in req.genre if g.strip()]
    else:
        genre_tokens = [t.strip().lower() for t in req.genre.replace("|", ",").split(",") if t.strip()]

    upload_time = pd.to_datetime(req.upload_time, errors="coerce")
    if upload_time.tzinfo is None:
        upload_time = upload_time.tz_localize("UTC")
    else:
        upload_time = upload_time.tz_convert("UTC")

    return {
        "title": req.title.strip(),
        "genre_tokens": genre_tokens,
        "language": req.language.strip().lower(),
        "duration_minutes": float(req.duration_minutes),
        "upload_time": upload_time,
        "tags": [t.strip().lower() for t in req.tags if t.strip()],
        "description": req.description or "",
    }


def _input_hash(req: PredictRequest) -> str:
    return hashlib.sha256(req.model_dump_json().encode()).hexdigest()[:16]


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    start = time.monotonic()
    request_id = str(uuid.uuid4())
    state = loader.get_state()

    if state.status != "ok":
        result = PredictResponse(
            trending_probability=0.0,
            predicted_label="unknown",
            model_version=None,
            top_features=[],
            grounded=False,
            ungrounded_reason=state.reason,
            detail="no promoted model is currently loaded" if state.reason == "no_model_loaded"
                   else f"model unavailable: {state.reason}",
            request_id=request_id,
            latency_ms=(time.monotonic() - start) * 1000,
        )
        _log(request_id, None, req, result, start)
        return result

    row = _to_row(req)
    bundle = state.bundle
    model = state.model
    metrics = state.metrics

    x_vector, oov_report, neighbour_summary, neighbours, row_full = featurize_one(
        row, bundle, k=config.NEIGHBOUR_K, min_sim=config.MIN_NEIGHBOUR_SIM,
    )
    p = float(model.predict_proba(x_vector)[0, 1])
    threshold = metrics["threshold"]
    roc_auc = metrics["test_metrics"]["roc_auc"]

    grounded, reason, detail, label = True, None, None, None

    if oov_report["oov_ratio"] > config.OOV_MAX:
        grounded = False
        reason = "unseen_categories"
        field = oov_report["oov_fields"][0]
        value = req.genre if field == "genre" else req.language
        detail = f"{field}='{value}' was not seen during training"
        label = "uncertain"
    elif neighbour_summary["neighbour_max_similarity"] < config.MIN_NEIGHBOUR_SIM:
        grounded = False
        reason = "out_of_distribution"
        detail = "Nothing in the training set is much like this."
        label = "uncertain"
    elif abs(p - threshold) < config.ABSTAIN_BAND and roc_auc < 0.70:
        grounded = False
        reason = "low_confidence_weak_model"
        detail = "The score is too close to the decision boundary for a model this uncertain overall."
        label = "uncertain"
    elif row_full.get("degraded") and oov_report["oov_ratio"] > 0:
        grounded = False
        reason = "degraded_input"
        detail = f"input required a correction ({row_full.get('degraded_reason')}) and also had unseen categories"
        label = "uncertain"

    if grounded:
        label = "trending" if p >= threshold else "not_trending"
        # top_features uses the raw (uncalibrated) model — see docs/02-trd.md §7.1
        features = top_features(state.raw_model, x_vector, bundle["feature_names"], row_full)
    else:
        features = []

    result = PredictResponse(
        trending_probability=p,
        predicted_label=label,
        model_version=f"{bundle['feature_set']}_v{state.version}",
        top_features=features,
        grounded=grounded,
        ungrounded_reason=reason,
        detail=detail,
        threshold=threshold,
        metrics_summary={
            "pr_auc": metrics["test_metrics"]["pr_auc"], "roc_auc": roc_auc,
            "precision": metrics["test_metrics"]["precision"], "recall": metrics["test_metrics"]["recall"],
            "f1": metrics["test_metrics"]["f1"], "base_rate": metrics["positive_rate"]["test"],
        },
        neighbour_summary={"k": config.NEIGHBOUR_K, **neighbour_summary},
        oov_report=oov_report,
        enrichment_used=False,
        request_id=request_id,
        latency_ms=(time.monotonic() - start) * 1000,
    )
    _log(request_id, state.version, req, result, start)
    return result


def _log(request_id: str, model_version, req: PredictRequest, result: PredictResponse, start: float) -> None:
    try:
        db.log_prediction(
            request_id=request_id, model_version=model_version, input_hash=_input_hash(req),
            trending_probability=result.trending_probability, predicted_label=result.predicted_label,
            grounded=result.grounded, ungrounded_reason=result.ungrounded_reason,
            latency_ms=(time.monotonic() - start) * 1000,
        )
    except Exception:
        pass  # logging a prediction must never fail the response
