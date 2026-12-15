"""
FastAPI service that scores one transaction.

Run from the project root:
    uvicorn app.api:app --reload

Then open http://127.0.0.1:8000/docs to try it in the browser.
"""

import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent))
from scoring import FEATURES, explain, load_bundle, score  # noqa: E402

app = FastAPI(
    title="Fraud Detection API",
    description="Scores a card transaction and explains the prediction.",
    version="1.0.0",
)
bundle = load_bundle()


class Transaction(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Values for V1..V28 and Amount (the original anonymized dataset columns).",
    )


@app.get("/health")
def health():
    return {"status": "ok", "decision_threshold": bundle["threshold"]}


@app.post("/predict")
def predict(tx: Transaction):
    missing = [f for f in FEATURES if f not in tx.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    if tx.features["Amount"] < 0:
        raise HTTPException(status_code=422, detail="Amount must be >= 0")

    df = pd.DataFrame([{f: tx.features[f] for f in FEATURES}])
    probability = float(score(bundle, df)[0])
    return {
        "fraud_probability": round(probability, 6),
        "flag_for_review": probability >= bundle["threshold"],
        "decision_threshold": round(bundle["threshold"], 6),
        "expected_loss_if_ignored": round(probability * tx.features["Amount"], 2),
        "top_reasons": explain(bundle, df)[0],
    }