"""Shared scoring logic used by both the API and the Streamlit demo."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ARTIFACTS = Path(__file__).parent / "artifacts"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_bundle():
    """Model + calibrator + decision threshold saved by src/analysis.py."""
    return joblib.load(ARTIFACTS / "fraud_model.joblib")


def load_sample():
    return pd.read_csv(ARTIFACTS / "sample_transactions.csv")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _prepare(df):
    """Same preprocessing as training: keep the 29 features, log-transform Amount."""
    X = df[FEATURES].astype(float).copy()
    X["Amount"] = np.log1p(X["Amount"])
    return X


def score(bundle, df):
    """Calibrated fraud probability for each row."""
    raw = bundle["model"].predict_proba(_prepare(df))[:, 1]
    return bundle["calibrator"].predict_proba(_logit(raw))[:, 1]


def explain(bundle, df, top=5):
    """Top features pushing each prediction toward (+) or away from (-) fraud.

    Uses LightGBM's built-in SHAP values (pred_contrib), so no extra library
    is needed. Contributions are in log-odds units.
    """
    X = _prepare(df)
    contrib = bundle["model"].predict(X, pred_contrib=True)[:, :-1]  # drop bias column
    results = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(contrib[i]))[:top]
        results.append([
            {
                "feature": FEATURES[j],
                "value": float(df[FEATURES[j]].iloc[i]),
                "contribution": round(float(contrib[i, j]), 3),
            }
            for j in order
        ])
    return results