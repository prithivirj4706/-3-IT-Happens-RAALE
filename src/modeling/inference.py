"""
Single-record featurisation — shared by POST /predict, GET /similar, and the
loader's startup canary check. Mirrors what train.py does in bulk, for one
record: build the soup, query the (train-only) similarity index, derive the
neighbour features, then encode. Never fits anything — transform only.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from src.features import text
from src.features.neighbour import summarise


def featurize_one(row: dict, bundle: dict, k: int, min_sim: float):
    soup = text.build_soup(row["title"], row["genre_tokens"], row["language"],
                            row["tags"], row["duration_minutes"])
    tfidf_vec = bundle["tfidf_vectorizer"].transform([soup])

    neighbours = bundle["similarity_index"].query(tfidf_vec, k=k)
    neighbour_summary = summarise(neighbours, min_sim)

    row_full = {**row, **neighbour_summary}
    encoder = bundle["encoder"]
    x_v1, oov_reports = encoder.transform([row_full])
    oov_report = oov_reports[0]

    if bundle["feature_set"] == "v1.1_with_text":
        x_final = sparse.hstack([sparse.csr_matrix(x_v1), tfidf_vec], format="csr")
    else:
        x_final = x_v1

    return x_final, oov_report, neighbour_summary, neighbours, row_full


def canary_row() -> dict:
    return {
        "title": "__canary__",
        "genre_tokens": ["drama"],
        "language": "en",
        "duration_minutes": 30.0,
        "upload_time": pd.Timestamp.now(tz="UTC"),
        "tags": ["test"],
        "description": "",
    }
