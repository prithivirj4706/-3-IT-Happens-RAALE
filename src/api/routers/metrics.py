"""GET /metrics — docs/03-app-flow.md §5.5. Held-out metrics for the
currently promoted version plus the live, non-secret operating config."""
from fastapi import APIRouter, HTTPException

from src import config
from src.store.loader import loader

router = APIRouter()


@router.get("/metrics")
def get_metrics():
    state = loader.get_state()
    if state.status != "ok":
        raise HTTPException(status_code=503, detail={"error": "no_model_loaded", "reason": state.reason})

    bundle = state.bundle
    return {
        "model_version": state.version,
        "feature_set": bundle["feature_set"],
        "metrics": state.metrics,
        "config": config.non_secret_snapshot(),
        "known_genres": bundle["encoder"].genre_vocab,
        "known_languages": bundle["encoder"].language_vocab,
    }
