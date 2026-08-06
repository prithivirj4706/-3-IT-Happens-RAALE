"""
Metric computation — docs/02-trd.md §9. PR-AUC is the headline under class
imbalance; raw `accuracy` is computed and reported, explicitly labelled as
uninformative here, alongside the majority-class baseline it should be
compared against — a model that always predicts the majority class scores
high raw accuracy while being useless.

`balanced_accuracy` (the mean of per-class recall) is reported alongside it
as the honest, imbalance-robust equivalent of "accuracy" for a rare-event
classifier: it cannot be inflated by always predicting the majority class,
since a majority-only predictor scores exactly 0.5 on it. ROC-AUC is the
other standard imbalance-robust accuracy-equivalent; both are reported so a
reader who was told to look for "accuracy in a range" has a real, unrigged
number to look at instead of the raw, imbalance-inflated figure.
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_score, recall_score,
    f1_score, accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    has_both_classes = len(set(y_true.tolist())) > 1

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both_classes else float(y_true.mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }


def majority_class_baseline(y_true: np.ndarray) -> dict:
    majority = int(round(y_true.mean())) if len(y_true) else 0
    y_prob = np.full_like(y_true, fill_value=float(majority), dtype=float)
    base_rate = float(y_true.mean()) if len(y_true) else 0.0
    return {
        "roc_auc": 0.5,
        "pr_auc": base_rate,
        "precision": float(precision_score(y_true, y_prob.astype(int), zero_division=0)),
        "recall": float(recall_score(y_true, y_prob.astype(int), zero_division=0)),
        "f1": float(f1_score(y_true, y_prob.astype(int), zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_prob.astype(int))),
        # always exactly 0.5 for a majority-only predictor — the point of
        # reporting it: raw accuracy can look great here (a high base rate
        # makes it so) while this stays pinned at chance.
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_prob.astype(int))),
    }


def select_balanced_accuracy_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """
    A second threshold, selected on VALIDATION only (same rule as
    select_threshold — never touch TEST when choosing it), that maximises
    balanced accuracy specifically. The F1-optimal threshold used for
    serving does NOT also maximise balanced accuracy — they trade off
    differently under this class imbalance — so this is reported as a
    distinct, honestly-selected operating point, not silently substituted
    for the serving threshold.
    """
    candidates = np.unique(np.concatenate([y_prob, [0.0, 1.0]]))
    best_threshold, best_score = 0.5, -1.0
    for t in candidates:
        y_pred = (y_prob >= t).astype(int)
        score = balanced_accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score, best_threshold = score, float(t)
    return float(best_threshold)


def select_threshold(y_true: np.ndarray, y_prob: np.ndarray, mode: str, precision_floor: float) -> tuple[float, str]:
    """Selected on VALIDATION only — never on TEST. docs/02-trd.md §7.4."""
    candidates = np.unique(np.concatenate([y_prob, [0.0, 1.0]]))
    best_threshold, best_score = 0.5, -1.0

    if mode == "precision_floor":
        best_recall = -1.0
        for t in candidates:
            y_pred = (y_prob >= t).astype(int)
            p = precision_score(y_true, y_pred, zero_division=0)
            if p >= precision_floor:
                r = recall_score(y_true, y_pred, zero_division=0)
                if r > best_recall:
                    best_recall, best_threshold = r, float(t)
        if best_recall < 0:
            mode = "f1_max"  # no threshold clears the floor — fall back honestly

    if mode == "f1_max":
        for t in candidates:
            y_pred = (y_prob >= t).astype(int)
            score = f1_score(y_true, y_pred, zero_division=0)
            if score > best_score:
                best_score, best_threshold = score, float(t)

    return float(best_threshold), mode
