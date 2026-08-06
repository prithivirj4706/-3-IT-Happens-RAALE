"""GET /similar — docs/03-app-flow.md §5.6. Neighbours are always drawn
from the TRAIN split, so this view can never leak a held-out test label."""
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from src import config
from src.api.schemas import NeighbourOut, SimilarResponse
from src.modeling.inference import featurize_one
from src.store.loader import loader

router = APIRouter()


@router.get("/similar", response_model=SimilarResponse)
def similar(
    title: str = Query(...),
    genre: str = Query(""),
    language: str = Query(""),
    tags: str = Query(""),
    duration_minutes: float = Query(30.0, gt=0),
    k: int = Query(None, ge=1, le=50),
):
    state = loader.get_state()
    if state.status != "ok":
        raise HTTPException(status_code=503, detail={"error": "no_model_loaded", "reason": state.reason})

    k = k or config.NEIGHBOUR_K
    row = {
        "title": title.strip(),
        "genre_tokens": [t.strip().lower() for t in genre.replace("|", ",").split(",") if t.strip()],
        "language": language.strip().lower(),
        "duration_minutes": float(duration_minutes),
        "tags": [t.strip().lower() for t in tags.replace("|", ",").split(",") if t.strip()],
    }
    row["upload_time"] = pd.Timestamp.now(tz="UTC")

    _, _, neighbour_summary, neighbours, _ = featurize_one(
        row, state.bundle, k=k, min_sim=0.0,
    )

    return SimilarResponse(
        k=k,
        neighbour_trending_rate=neighbour_summary["neighbour_trending_rate"],
        max_similarity=neighbour_summary["neighbour_max_similarity"],
        model_version=state.version,
        neighbours=[
            NeighbourOut(title=n.title, similarity=n.similarity, trended=bool(n.label),
                          genre=n.genre, language=n.language)
            for n in neighbours
        ],
    )
