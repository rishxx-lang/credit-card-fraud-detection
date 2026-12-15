# credit-card-fraud-detection
# Credit Card Fraud Detection

An end-to-end fraud detection system on a highly imbalanced dataset (0.17% fraud). Instead of chasing accuracy, the project focuses on **honest evaluation** (time-based splits, PR-AUC, no leakage) and **business-cost decision making** (the alert threshold is chosen to minimize money lost, not to maximize F1).

**[Live demo](https://YOUR-APP.streamlit.app)** | Python, LightGBM, SHAP, FastAPI, Streamlit

![Dashboard](reports/figures/dashboard.png)

## Highlights

- **Time-based validation:** train on the earliest 60% of transactions, tune on the next 20%, test on the latest 20%. This mimics real deployment, where a model scores future transactions it has never seen.
- **Right metric for the problem:** a model that always predicts "not fraud" is 99.8% accurate and catches nothing, so models are compared on PR-AUC, precision and recall.
- **Cost-based threshold:** a missed fraud costs its transaction amount and a false alarm costs a fixed review fee, so the threshold is the one with the lowest total cost on validation data.
- **Explainable:** every prediction comes with SHAP values showing which features pushed it toward fraud.
- **Deployed:** a FastAPI scoring endpoint and an interactive Streamlit demo.

## The problem

Fraud is rare, so the usual habits break:

| Pitfall | What this project does instead |
|---|---|
| Accuracy looks great for a useless model | Evaluates with PR-AUC, precision and recall |
| Random train/test splits leak future patterns into training | Splits chronologically |
| "Best F1" ignores that fraud amounts vary hugely | Chooses the threshold by total business cost |
| Black-box scores | Calibrated probabilities plus SHAP explanations |

## Dataset

[Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions over 48 hours, of which 492 (0.172%) are fraud. Features `V1`-`V28` are anonymized PCA components, plus `Time` and `Amount`. There are no missing values.

![Class balance](reports/figures/01_class_balance.png)

## Approach

1. **EDA** (`src/eda.py`): class imbalance, amount distributions, time patterns.
2. **Split** (`src/data.py`): chronological 60/20/20. `Time` is dropped as a feature and `Amount` is log-transformed. Scaling is fitted on training data only.
3. **Baselines** (`src/baselines.py`): logistic regression with class weights, and an unsupervised Isolation Forest.
4. **Gradient boosting** (`src/train_lgbm.py`): LightGBM with early stopping on validation PR-AUC, compared with and without `scale_pos_weight`.
5. **Decision layer** (`src/analysis.py`):
   - Platt-scaling calibration fitted on the validation set
   - Cost-optimal threshold chosen on validation, reported on test
   - SHAP explanations
   - Error analysis of missed frauds

The test set is touched only once, to report results. Early stopping, calibration and thresholds all use the validation set.

## Results

All numbers below are on the **held-out test set**: the latest 20% of transactions, containing 75 frauds.

### Model comparison

| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Random guess | 0.00XX | - | - |
| Isolation Forest (unsupervised) | X.XX | X.XX | X.XX |
| Logistic Regression | X.XX | X.XX | X.XX |
| **LightGBM** | **X.XX** | **X.XX** | **X.XX** |

![Precision-recall curves](reports/figures/06_model_comparison_pr.png)

### Cost-based decisions

Assumptions: a missed fraud costs its transaction amount, and a false alarm costs 5 currency units (analyst review). The amounts in the dataset have no stated currency.

| Policy | Flagged | Frauds caught | False alarms | Total cost |
|---|---|---|---|---|
| Flag nothing | 0 | 0 | 0 | XX |
| F1-optimal threshold | XX | XX | XX | XX |
| **Cost-optimal threshold (0.343)** | XX | **55 of 75** | XX | **XX** |

![Cost curve](reports/figures/09_cost_curve.png)

### Calibration

Calibrating the probabilities reduced the Brier score on the test set from X.XXXXXX to X.XXXXXX, so a predicted 30% means roughly a 30% chance of fraud.

![Calibration](reports/figures/08_calibration.png)

### What drives the predictions

![SHAP summary](reports/figures/10_shap_summary.png)

The features are anonymized, so only their relative influence is meaningful.

## Error analysis

At the cost-optimal threshold the model caught 55 of the 75 test frauds and missed 20. The missed frauds account for **38% of the total fraud amount**, so a few high-value misses matter more than the count suggests. The two largest missed transactions (around 296 and 237) scored 0.33 and 0.08, just below or well below the 0.343 threshold. A rule that compares the expected loss (probability x amount) with the review cost would flag the 296 transaction, which is the motivation for the amount-aware policy listed under future work.

The full list is in `reports/missed_frauds.csv`.

## Limitations

- **Small test set.** 75 frauds means small differences between models are within noise. Treat the ranking as indicative, not definitive.
- **Cost assumptions are illustrative.** The review cost of 5 is an assumption, not measured. The threshold would change with real costs.
- **One dataset, two days of data.** Fraud patterns drift over months, and this data cannot show that.
- **Anonymized features.** SHAP shows which components matter, but not what they mean in business terms.
- **No fraud feedback loop.** A production system would retrain regularly and monitor drift.

## Run it yourself

```powershell
git clone https://github.com/YOUR-USERNAME/credit-card-fraud-detection.git
cd credit-card-fraud-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download `creditcard.csv` from Kaggle and place it in `data/raw/`. Then, from the project root:

```powershell
python src/eda.py          # charts and data summary
python src/baselines.py    # logistic regression + Isolation Forest
python src/train_lgbm.py   # LightGBM and model comparison
python src/analysis.py     # calibration, cost threshold, SHAP, saves the app model
streamlit run app/dashboard.py
uvicorn app.api:app --reload   # API docs at http://127.0.0.1:8000/docs
```

### API

`POST /predict` takes the 28 `V` features and `Amount`, and returns:

```json
{
  "fraud_probability": 0.975,
  "flag_for_review": true,
  "decision_threshold": 0.343,
  "expected_loss_if_ignored": 50.09,
  "top_reasons": [{"feature": "V14", "value": -6.2, "contribution": 2.4}]
}
```

## Project structure

```
src/
  eda.py           exploratory analysis
  data.py          loading and time-based split
  evaluate.py      metrics and threshold selection
  baselines.py     logistic regression, Isolation Forest
  train_lgbm.py    LightGBM and model comparison
  analysis.py      calibration, cost threshold, SHAP, error analysis
app/
  scoring.py       shared scoring and explanation logic
  api.py           FastAPI endpoint
  dashboard.py     Streamlit demo
  artifacts/       saved model and sample transactions
reports/           result tables and figures
```

## Future work

- Amount-aware decision rule (flag when probability x amount exceeds review cost) instead of one global threshold
- Rolling (walk-forward) validation across more time windows
- Test on a larger, more realistic dataset such as IEEE-CIS Fraud
- Drift monitoring and scheduled retraining
- Compare against a neural network or an ensemble
