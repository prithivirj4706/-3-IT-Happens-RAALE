"""GET /health — docs/03-app-flow.md §5.3. Not-ok until a valid, gate-clearing
model is genuinely loaded. Enrichment being down never affects `status`."""
from fastapi import APIRouter, Response

from src import config
from src.api.deps import uptime_s
from src.api.schemas import HealthResponse
from src.enrichment.tmdb import is_connected
from src.store.loader import loader

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(response: Response):
    state = loader.get_state()
    ok = state.status == "ok"
    response.status_code = 200 if ok else 503
    enrichment_connected = is_connected() if config.ENRICHMENT_ENABLED else None
    return HealthResponse(
        status="ok" if ok else "degraded",
        model_loaded=ok,
        enrichment_api_connected=enrichment_connected,
        reason=state.reason,
        model_version=state.version,
        feature_schema_version=state.bundle["schema_version"] if state.bundle else None,
        uptime_s=uptime_s(),
    )
