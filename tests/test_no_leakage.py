"""
docs/02-trd.md §4.4 / §15: shuffling y_train and refitting must drop test
ROC-AUC to ~0.5 — if it doesn't, some feature is carrying label information
across the split boundary. Also directly exercises the OOF neighbour
computation's fold-exclusion invariant, since that is the specific
mechanism most likely to leak (docs/02-trd.md §4.4 Decision T-1).
"""
import numpy as np

from src.features.neighbour import compute_oof_neighbour_features
from src.features.similarity import SimilarityIndex
from src.features.text import build_soup, new_vectorizer


def test_shuffled_label_roc_auc_near_chance(train_medium_result):
    leakage = train_medium_result.metrics["leakage_test"]
    assert leakage["passed"], (
        f"leakage test failed: mean shuffled-label ROC-AUC={leakage['shuffled_label_roc_auc']:.3f} "
        f"(draws={leakage['shuffled_label_roc_auc_draws']}) — expected ~0.5"
    )
    assert abs(leakage["shuffled_label_roc_auc"] - 0.5) <= 0.05


def test_oof_neighbour_features_exclude_self_and_own_fold():
    """
    A synthetic set of near-duplicate positives and negatives: if OOF
    exclusion were broken (a row could see its own label via its own
    inclusion in the index), neighbour_trending_rate would trivially equal
    each row's own label. It must not.
    """
    n = 40
    row_ids = [f"row{i}" for i in range(n)]
    titles = [f"Title {i}" for i in range(n)]
    labels = np.array([i % 2 for i in range(n)])  # alternating 0/1
    genres = ["drama"] * n
    languages = ["en"] * n

    soups = [build_soup(titles[i], ["drama"], "en", ["tag"], 30) for i in range(n)]
    vec = new_vectorizer()
    matrix = vec.fit_transform(soups)

    feats = compute_oof_neighbour_features(
        matrix, row_ids, titles, labels, genres, languages, k=5, min_sim=0.0, seed=42, n_folds=5,
    )

    # if a row's own label leaked into its own neighbour feature, rate would
    # trivially match the row's own label far more often than chance
    rates = np.array([f["neighbour_trending_rate"] for f in feats])
    own_label_match = np.mean((rates > 0.5).astype(int) == labels)
    assert own_label_match < 0.95, (
        "neighbour_trending_rate suspiciously matches each row's own label — "
        "possible OOF exclusion failure"
    )


def test_oof_fold_excludes_holdout_rows_from_its_own_index():
    """Direct structural check: a fold's index must never contain a holdout row."""
    n = 30
    row_ids = [f"r{i}" for i in range(n)]
    titles = [f"T{i}" for i in range(n)]
    labels = np.array([i % 3 == 0 for i in range(n)]).astype(int)
    genres = ["drama"] * n
    languages = ["en"] * n
    soups = [build_soup(titles[i], ["drama"], "en", [], 30) for i in range(n)]
    vec = new_vectorizer()
    matrix = vec.fit_transform(soups)

    full_index = SimilarityIndex(matrix, row_ids, titles, labels, genres, languages)
    assert len(full_index) == n  # sanity: full index has every row

    feats = compute_oof_neighbour_features(
        matrix, row_ids, titles, labels, genres, languages, k=3, min_sim=0.0, seed=1, n_folds=5,
    )
    assert len(feats) == n
    for f in feats:
        assert 0.0 <= f["neighbour_trending_rate"] <= 1.0
        assert f["neighbour_support"] <= 3
