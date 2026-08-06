"""
Save/load the versioned encoder bundle — docs/05-backend-schema.md §6.
Everything needed to turn a raw record into a feature vector and a
neighbour lookup lives in one joblib file; nothing here is refit at load.
"""
from datetime import datetime, timezone
from pathlib import Path

import joblib

from src.features import SCHEMA_VERSION


def save_bundle(path: str, *, encoder, tfidf_vectorizer, similarity_index,
                 feature_names: list[str], id_source: str, feature_set: str) -> None:
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "encoder": encoder,
        "tfidf_vectorizer": tfidf_vectorizer,
        "similarity_index": similarity_index,
        "feature_names": feature_names,
        "denylist_checked": True,
        "id_source": id_source,
        "feature_set": feature_set,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: str) -> dict:
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"encoder bundle schema_version={bundle.get('schema_version')} "
            f"!= running SCHEMA_VERSION={SCHEMA_VERSION}"
        )
    return bundle
