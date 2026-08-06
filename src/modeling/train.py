"""
The training pipeline — docs/02-trd.md §4.2. Pure function of a DataFrame
and a config; touches no database. The API job runner (src/api/jobs.py)
wraps this with progress persistence; the CLI entry point (src/train.py)
wraps it for `make verify-repro`.

Everything fitted (categorical vocab, TF-IDF, similarity index, scaler) is
fit on TRAIN only. TEST is touched exactly once, after the threshold is
already fixed on VALIDATION. See docs/02-trd.md §4.2 for why both of those
are non-negotiable.
"""
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config as cfg
from src.features import assert_no_denylisted_columns
from src.features.clean import clean_dataframe
from src.features.encode import FeatureEncoder
from src.features.schema import apply_column_mapping, missing_required_fields
from src.features.similarity import SimilarityIndex
from src.features.text import build_soup, new_vectorizer
from src.features.neighbour import compute_oof_neighbour_features, compute_neighbour_features_batch
from src.modeling.evaluate import (
    compute_metrics, majority_class_baseline, select_balanced_accuracy_threshold, select_threshold,
)
from src.modeling.split import assign_split, dataset_fingerprint, derive_row_id, set_all_seeds


class InsufficientDataError(ValueError):
    def __init__(self, reason: str, detail: str = "", row_errors: list | None = None,
                 rows_processed: int = 0, rows_failed: int = 0):
        self.reason = reason
        self.row_errors = row_errors or []
        self.rows_processed = rows_processed
        self.rows_failed = rows_failed
        super().__init__(detail or reason)


@dataclass
class TrainingResult:
    rows_received: int
    rows_processed: int
    rows_failed: int
    row_errors: list
    column_mapping: dict
    dataset_fingerprint: str
    model_blob: dict
    encoder_bundle_kwargs: dict
    metrics: dict
    promoted: bool
    reason_not_promoted: str | None


CANDIDATES = [
    ("logreg", "v1"), ("logreg", "v1.1"), ("rf", "v1"), ("rf", "v1.1"),
]


def _make_model(family: str, seed: int):
    if family == "logreg":
        return LogisticRegression(
            penalty="l2", C=1.0, solver="liblinear",
            class_weight="balanced", max_iter=1000, random_state=seed,
        )
    return RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=seed, n_jobs=1,
    )


def _feature_matrix(x_v1: np.ndarray, tfidf_matrix, feature_set: str):
    if feature_set == "v1":
        return x_v1
    return sparse.hstack([sparse.csr_matrix(x_v1), tfidf_matrix], format="csr")


def run_training(df, seed: int = None, progress_cb=None) -> TrainingResult:
    """
    progress_cb(rows_processed, rows_failed, phase) is called at each
    meaningful checkpoint so a caller can persist live status.
    """
    seed = cfg.SEED if seed is None else seed
    set_all_seeds(seed)

    def report(processed, failed, phase):
        if progress_cb:
            progress_cb(processed, failed, phase)

    rows_received = len(df)
    assert_no_denylisted_columns(df.columns)

    column_mapping = apply_column_mapping(list(df.columns))
    mapped_df = df.rename(columns=column_mapping)
    mapped_canonical = set(column_mapping.values())

    missing = missing_required_fields(mapped_canonical)
    if missing:
        raise InsufficientDataError("missing_required_columns", f"missing columns: {missing}")

    report(0, 0, "cleaning")
    clean_df, row_errors = clean_dataframe(mapped_df, require_label=True)
    rows_processed_clean = len(clean_df)
    rows_failed = len(row_errors)
    report(rows_processed_clean, rows_failed, "cleaning")

    if rows_processed_clean < cfg.MIN_TRAIN_ROWS:
        raise InsufficientDataError(
            "insufficient_valid_rows",
            f"only {rows_processed_clean} valid rows (need >= {cfg.MIN_TRAIN_ROWS})",
            row_errors=row_errors, rows_processed=rows_processed_clean, rows_failed=rows_failed,
        )

    labels_present = set(clean_df["label"].unique().tolist())
    if len(labels_present) < 2:
        raise InsufficientDataError(
            "single_class_label", f"only label(s) {labels_present} present",
            row_errors=row_errors, rows_processed=rows_processed_clean, rows_failed=rows_failed,
        )

    report(rows_processed_clean, rows_failed, "splitting")
    rows = clean_df.to_dict("records")
    for r in rows:
        r["row_id"] = derive_row_id(r)
        r["split"] = assign_split(r["row_id"], cfg.SPLIT_SALT)
        r["genre_display"] = "|".join(r["genre_tokens"]) if r["genre_tokens"] else ""

    fingerprint = dataset_fingerprint(rows)

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]

    if not train_rows or not val_rows or not test_rows:
        raise InsufficientDataError(
            "insufficient_valid_rows",
            f"split produced train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}; "
            f"need >=1 in each — add more rows",
            row_errors=row_errors, rows_processed=rows_processed_clean, rows_failed=rows_failed,
        )
    if len(set(r["label"] for r in train_rows)) < 2:
        raise InsufficientDataError(
            "single_class_label", "train split has only one class after splitting",
            row_errors=row_errors, rows_processed=rows_processed_clean, rows_failed=rows_failed,
        )

    # --- similarity engine: soup + TF-IDF fit on TRAIN only ---
    report(rows_processed_clean, rows_failed, "building_index")
    for r in rows:
        r["soup"] = build_soup(r["title"], r["genre_tokens"], r["language"], r["tags"], r["duration_minutes"])

    vectorizer = new_vectorizer()
    train_tfidf = vectorizer.fit_transform([r["soup"] for r in train_rows])
    val_tfidf = vectorizer.transform([r["soup"] for r in val_rows])
    test_tfidf = vectorizer.transform([r["soup"] for r in test_rows])

    train_labels = np.array([r["label"] for r in train_rows])
    train_row_ids = [r["row_id"] for r in train_rows]
    train_titles = [r["title"] for r in train_rows]
    train_genres = [r["genre_display"] for r in train_rows]
    train_languages = [r["language"] for r in train_rows]

    full_train_index = SimilarityIndex(train_tfidf, train_row_ids, train_titles, train_labels,
                                        train_genres, train_languages)

    # --- neighbour features: OOF for TRAIN, direct query for VAL/TEST ---
    oof_feats = compute_oof_neighbour_features(
        train_tfidf, train_row_ids, train_titles, train_labels, train_genres, train_languages,
        k=cfg.NEIGHBOUR_K, min_sim=cfg.MIN_NEIGHBOUR_SIM, seed=seed,
    )
    for r, feats in zip(train_rows, oof_feats):
        r.update(feats)

    val_feats = compute_neighbour_features_batch(full_train_index, val_tfidf, cfg.NEIGHBOUR_K, cfg.MIN_NEIGHBOUR_SIM)
    for r, feats in zip(val_rows, val_feats):
        r.update(feats)

    test_feats = compute_neighbour_features_batch(full_train_index, test_tfidf, cfg.NEIGHBOUR_K, cfg.MIN_NEIGHBOUR_SIM)
    for r, feats in zip(test_rows, test_feats):
        r.update(feats)

    # --- categorical/numeric encoder: fit on TRAIN only ---
    report(rows_processed_clean, rows_failed, "fitting_encoders")
    encoder = FeatureEncoder().fit(train_rows)
    x_train_v1, _ = encoder.transform(train_rows)
    x_val_v1, _ = encoder.transform(val_rows)
    x_test_v1, _ = encoder.transform(test_rows)

    y_train = train_labels
    y_val = np.array([r["label"] for r in val_rows])
    y_test = np.array([r["label"] for r in test_rows])

    feature_matrices = {
        ("train", "v1"): x_train_v1, ("val", "v1"): x_val_v1, ("test", "v1"): x_test_v1,
        ("train", "v1.1"): _feature_matrix(x_train_v1, train_tfidf, "v1.1"),
        ("val", "v1.1"): _feature_matrix(x_val_v1, val_tfidf, "v1.1"),
        ("test", "v1.1"): _feature_matrix(x_test_v1, test_tfidf, "v1.1"),
    }

    # --- candidate search: best validation PR-AUC wins ---
    report(rows_processed_clean, rows_failed, "training")
    candidate_comparison = []
    best = None  # (val_pr_auc, family, feature_set, fitted_model)
    for family, feature_set in CANDIDATES:
        model = _make_model(family, seed)
        model.fit(feature_matrices[("train", feature_set)], y_train)
        val_prob = model.predict_proba(feature_matrices[("val", feature_set)])[:, 1]
        val_pr_auc = float(average_precision_score(y_val, val_prob)) if len(set(y_val.tolist())) > 1 else 0.0
        val_roc_auc = float(roc_auc_score(y_val, val_prob)) if len(set(y_val.tolist())) > 1 else 0.5
        candidate_comparison.append({
            "model_family": family, "feature_set": feature_set,
            "val_pr_auc": val_pr_auc, "val_roc_auc": val_roc_auc,
        })
        rank = (val_pr_auc, 0 if family == "logreg" else -1, 0 if feature_set == "v1" else -1)
        if best is None or rank > best[0]:
            best = (rank, family, feature_set, model)

    _, winner_family, winner_feature_set, winner_model = best
    x_train_w = feature_matrices[("train", winner_feature_set)]
    x_val_w = feature_matrices[("val", winner_feature_set)]
    x_test_w = feature_matrices[("test", winner_feature_set)]

    # --- calibration on VALIDATION ---
    report(rows_processed_clean, rows_failed, "calibrating")
    calibration_method = "isotonic" if len(val_rows) >= 1000 else "sigmoid"
    calibrated = CalibratedClassifierCV(FrozenEstimator(winner_model), method=calibration_method)
    calibrated.fit(x_val_w, y_val)

    val_prob_calibrated = calibrated.predict_proba(x_val_w)[:, 1]
    threshold, threshold_rule = select_threshold(y_val, val_prob_calibrated, cfg.THRESHOLD_MODE, cfg.PRECISION_FLOOR)

    # --- leakage test: shuffle y_train only, refit the winner's raw model family, check TEST ROC-AUC -> ~0.5 ---
    # A single shuffle draw is a noisy estimator on hackathon-sized data (empirically
    # std ~0.07 for a single draw on ~4k train rows) — a real leak shows up as a
    # consistent, large deviation across draws, while pure noise averages back toward
    # 0.5. We average N_LEAKAGE_SHUFFLES independent draws to cut that noise down
    # (~sqrt(N) reduction) before comparing to the ±0.05 band, rather than widening the
    # band itself, which would make the test blind to a real leak just as easily.
    N_LEAKAGE_SHUFFLES = 15
    shuffled_aucs = []
    for i in range(N_LEAKAGE_SHUFFLES):
        rng = np.random.RandomState(seed + 1 + i)
        y_train_shuffled = y_train.copy()
        rng.shuffle(y_train_shuffled)
        shuffled_model = _make_model(winner_family, seed)
        shuffled_model.fit(x_train_w, y_train_shuffled)
        shuffled_test_prob = shuffled_model.predict_proba(x_test_w)[:, 1]
        shuffled_aucs.append(
            float(roc_auc_score(y_test, shuffled_test_prob)) if len(set(y_test.tolist())) > 1 else 0.5
        )
    shuffled_roc_auc = float(np.mean(shuffled_aucs))
    leakage_passed = abs(shuffled_roc_auc - 0.5) <= 0.05

    # A second threshold, selected on VALIDATION only (never test), that
    # maximises balanced accuracy specifically — it is not the same
    # threshold as the F1-optimal one used for serving. Reported as a
    # distinct, honestly-selected operating point (docs/02-trd.md §7.4).
    balanced_acc_threshold = select_balanced_accuracy_threshold(y_val, val_prob_calibrated)

    # --- evaluate once on TEST ---
    report(rows_processed_clean, rows_failed, "evaluating")
    test_prob_calibrated = calibrated.predict_proba(x_test_w)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob_calibrated, threshold)
    test_metrics_at_balanced_threshold = compute_metrics(y_test, test_prob_calibrated, balanced_acc_threshold)
    baseline = majority_class_baseline(y_test)

    base_rate = float(y_test.mean())
    gate_passed = (
        test_metrics["roc_auc"] >= cfg.MIN_ROC_AUC
        and test_metrics["pr_auc"] >= cfg.MIN_PR_AUC_LIFT * base_rate
        and leakage_passed
    )
    actual_lift = (test_metrics["pr_auc"] / base_rate) if base_rate > 0 else 0.0

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_salt": cfg.SPLIT_SALT,
        "id_source": "id" if all(r.get("id") for r in rows) else "hash(title|upload_time|duration)",
        "dataset_fingerprint": fingerprint,
        "rows": {
            "total": rows_received, "train": len(train_rows), "val": len(val_rows),
            "test": len(test_rows), "excluded": rows_failed,
        },
        "label_definition": "external_csv_label_column",
        "positive_rate": {
            "train": float(y_train.mean()), "val": float(y_val.mean()), "test": float(y_test.mean()),
        },
        "model_family": winner_family,
        "model_params": {k: v for k, v in winner_model.get_params().items()
                          if isinstance(v, (int, float, str, bool)) or v is None},
        "calibration_method": calibration_method,
        "threshold": threshold,
        "threshold_rule": threshold_rule,
        "balanced_accuracy_threshold": balanced_acc_threshold,
        "test_metrics_at_balanced_accuracy_threshold": test_metrics_at_balanced_threshold,
        "leakage_test": {
            "passed": leakage_passed,
            "shuffled_label_roc_auc": shuffled_roc_auc,
            "shuffled_label_roc_auc_draws": shuffled_aucs,
        },
        "test_metrics": test_metrics,
        "baseline_metrics": {"majority_class": baseline},
        "feature_set": winner_feature_set,
        "feature_count": x_train_w.shape[1],
        "candidate_comparison": candidate_comparison,
        "promotion_gate": {
            "passed": gate_passed,
            "min_roc_auc": cfg.MIN_ROC_AUC,
            "min_pr_auc_lift": cfg.MIN_PR_AUC_LIFT,
            "actual_pr_auc_lift": actual_lift,
        },
    }

    model_blob = {
        "model": calibrated,
        "raw_model": winner_model,   # uncalibrated — used for top_features (coef_/feature_importances_)
        "model_family": winner_family,
        "feature_set": "v1.1_with_text" if winner_feature_set == "v1.1" else "v1_metadata_only",
    }

    feature_names = list(encoder.feature_names)
    if winner_feature_set == "v1.1":
        feature_names = feature_names + [f"tfidf={t}" for t in vectorizer.get_feature_names_out()]

    encoder_bundle_kwargs = {
        "encoder": encoder,
        "tfidf_vectorizer": vectorizer,
        "similarity_index": full_train_index,
        "feature_names": feature_names,
        "id_source": metrics["id_source"],
        "feature_set": model_blob["feature_set"],
    }

    report(rows_processed_clean, rows_failed, "writing")

    return TrainingResult(
        rows_received=rows_received,
        rows_processed=rows_processed_clean,
        rows_failed=rows_failed,
        row_errors=row_errors,
        column_mapping=column_mapping,
        dataset_fingerprint=fingerprint,
        model_blob=model_blob,
        encoder_bundle_kwargs=encoder_bundle_kwargs,
        metrics=metrics,
        promoted=gate_passed,
        reason_not_promoted=None if gate_passed else "metrics_below_gate",
    )
