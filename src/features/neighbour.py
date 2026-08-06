"""
neighbour_trending_rate and friends — the bridge feature between the
similarity engine and the classifier. docs/02-trd.md §4.4.

TRAIN rows get this out-of-fold (5-fold, self and same-fold neighbours
excluded) so the classifier cannot read labels through neighbour identity.
VAL/TEST/inference rows query the full-TRAIN index directly since they are
not in it. Getting this wrong is the single most likely source of silent
target leakage in this build — see tests/test_no_leakage.py.
"""
import numpy as np
from scipy import sparse
from sklearn.model_selection import KFold

from src.features.similarity import SimilarityIndex

FEATURE_NAMES = ["neighbour_trending_rate", "neighbour_max_similarity", "neighbour_support"]


def summarise(neighbours, min_sim: float) -> dict:
    usable = [n for n in neighbours if n.similarity >= min_sim]
    if not usable:
        return {"neighbour_trending_rate": 0.0, "neighbour_max_similarity": 0.0, "neighbour_support": 0}
    weights = np.array([n.similarity for n in usable])
    labels = np.array([n.label for n in usable])
    rate = float(np.average(labels, weights=weights))
    return {
        "neighbour_trending_rate": rate,
        "neighbour_max_similarity": float(max(n.similarity for n in neighbours)) if neighbours else 0.0,
        "neighbour_support": len(usable),
    }


def compute_oof_neighbour_features(matrix: sparse.csr_matrix, row_ids: list[str], titles: list[str],
                                    labels: np.ndarray, genres: list[str], languages: list[str],
                                    k: int, min_sim: float, seed: int, n_folds: int = 5) -> list[dict]:
    n = matrix.shape[0]
    out: list[dict | None] = [None] * n
    if n < n_folds * 2:
        # too few rows to fold meaningfully — every row gets a neutral prior
        return [{"neighbour_trending_rate": float(labels.mean()) if n else 0.0,
                 "neighbour_max_similarity": 0.0, "neighbour_support": 0} for _ in range(n)]

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold_train_idx, fold_holdout_idx in kf.split(np.arange(n)):
        fold_index = SimilarityIndex(
            matrix[fold_train_idx], [row_ids[i] for i in fold_train_idx],
            [titles[i] for i in fold_train_idx], labels[fold_train_idx],
            [genres[i] for i in fold_train_idx], [languages[i] for i in fold_train_idx],
        )
        for i in fold_holdout_idx:
            neighbours = fold_index.query(matrix[i], k=k)
            out[i] = summarise(neighbours, min_sim)
    return out  # type: ignore[return-value]


def compute_neighbour_features_batch(index: SimilarityIndex, matrix: sparse.csr_matrix,
                                      k: int, min_sim: float) -> list[dict]:
    out = []
    for i in range(matrix.shape[0]):
        neighbours = index.query(matrix[i], k=k)
        out.append(summarise(neighbours, min_sim))
    return out
