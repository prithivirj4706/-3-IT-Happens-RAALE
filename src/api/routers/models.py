"""GET /models, POST /models/{version}/promote — docs/03-app-flow.md §5.7 (stretch)."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from src import config
from src.api.schemas import ModelVersionOut
from src.store import manifest
from src.store.loader import loader

router = APIRouter()


@router.get("/models", response_model=list[ModelVersionOut])
def list_models():
    m = manifest.read()
    out = []
    for v in sorted(m["versions"], key=lambda x: -x["version"]):
        metrics_path = Path(config.MODEL_STORE_PATH) / v["metrics_file"]
        test_roc_auc = test_pr_auc = None
        feature_set = None
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            test_roc_auc = metrics["test_metrics"]["roc_auc"]
            test_pr_auc = metrics["test_metrics"]["pr_auc"]
            feature_set = metrics.get("feature_set")
        out.append(ModelVersionOut(
            version=v["version"], created_at=v["created_at"], promoted=v["promoted"],
            is_current=(m["current"] == v["version"]), test_roc_auc=test_roc_auc, test_pr_auc=test_pr_auc,
            feature_set=feature_set,
        ))
    return out


@router.post("/models/{version}/promote")
def promote_model(version: int):
    m = manifest.read()
    if not any(v["version"] == version for v in m["versions"]):
        raise HTTPException(status_code=404, detail={"error": "unknown_version"})
    manifest.promote(version)
    loader.reload()
    return {"promoted": version}
