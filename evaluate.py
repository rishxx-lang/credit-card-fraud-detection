"""Metrics that make sense for highly imbalanced problems."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, scores):
    """Pick the score threshold that maximizes F1.

    IMPORTANT: call this on VALIDATION data only, then reuse the same
    threshold on the test set. Choosing it on test data would be cheating.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return thresholds[np.argmax(f1)]


def evaluate(y_true, scores, threshold):
    """Threshold-free metrics (PR-AUC, ROC-AUC) plus metrics at one threshold."""
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "flagged": int(pred.sum()),
        "frauds_caught": int(((pred == 1) & (y_true == 1)).sum()),
        "frauds_total": int(y_true.sum()),
    }