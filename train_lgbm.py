"""
Phase 3: gradient boosting (LightGBM) with time-based validation.

Run from the project root:
    python src/train_lgbm.py

Compares:
  - Logistic Regression (the Phase 2 baseline, retrained here for a fair table)
  - LightGBM, no imbalance handling
  - LightGBM, with scale_pos_weight

Rules that keep the evaluation honest:
  * The model is trained on TRAIN only.
  * Early stopping and the decision threshold use VALIDATION only.
  * TEST is touched once, at the very end, to report results.
"""

import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import get_xy, load_data, time_split
from evaluate import best_f1_threshold, evaluate

warnings.filterwarnings("ignore", message=".*eval_set.*")  # harmless LightGBM notice

FIG_DIR = Path("reports/figures")
MODEL_DIR = Path("models")
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# 1. Data (same chronological split as Phase 2)
# ------------------------------------------------------------------
df = load_data()
train, val, test = time_split(df)
X_train, y_train = get_xy(train)
X_val, y_val = get_xy(val)
X_test, y_test = get_xy(test)

n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
spw = n_neg / n_pos
print(f"Train: {n_pos} frauds / {n_neg:,} normal -> scale_pos_weight = {spw:.0f}")

# ------------------------------------------------------------------
# 2. Models
# ------------------------------------------------------------------
logreg = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
logreg.fit(X_train, y_train)

lgbm_params = dict(
    n_estimators=2000,       # upper limit; early stopping picks the real number
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)


def fit_lgbm(**extra):
    model = lgb.LGBMClassifier(**lgbm_params, **extra)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",   # PR-AUC, not accuracy or logloss
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


lgbm_plain = fit_lgbm()
lgbm_weighted = fit_lgbm(scale_pos_weight=spw)
print(f"Best iteration -> plain: {lgbm_plain.best_iteration_}, "
      f"weighted: {lgbm_weighted.best_iteration_}")

models = {
    "Logistic Regression": logreg,
    "LightGBM (plain)": lgbm_plain,
    "LightGBM (scale_pos_weight)": lgbm_weighted,
}

# ------------------------------------------------------------------
# 3. Evaluate: threshold from VALIDATION, numbers reported on TEST
# ------------------------------------------------------------------
rows, curves = [], {}
for name, model in models.items():
    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    threshold = best_f1_threshold(y_val, val_scores)
    result = evaluate(y_test, test_scores, threshold)
    result["model"] = name
    result["threshold"] = threshold
    rows.append(result)
    curves[name] = precision_recall_curve(y_test, test_scores)

results = pd.DataFrame(rows).set_index("model")
prevalence = y_test.mean()

print("\n" + "=" * 70)
print("TEST SET RESULTS")
print("=" * 70)
print(f"Random-guess PR-AUC (= fraud rate in test): {prevalence:.4f}\n")
print(results[["pr_auc", "roc_auc", "precision", "recall", "f2"]].round(3).to_string())
print()
for name, r in results.iterrows():
    print(f"{name}: flagged {int(r['flagged']):,}, "
          f"caught {int(r['frauds_caught'])} of {int(r['frauds_total'])} frauds")

results.round(4).to_csv("reports/model_comparison.csv")

# ------------------------------------------------------------------
# 4. Charts
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 5))
for name, (p, r, _) in curves.items():
    ax.plot(r, p, label=f"{name} ({results.loc[name, 'pr_auc']:.2f})")
ax.axhline(prevalence, color="gray", linestyle="--", label="Random guess")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall curves (test set)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "06_model_comparison_pr.png", dpi=150)
plt.close(fig)

best_name = results["pr_auc"].idxmax()
best_model = models[best_name]
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.booster_.feature_importance(importance_type="gain"),
                    index=X_train.columns).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot(kind="barh", ax=ax, color="#4c72b0")
    ax.set_xlabel("Importance (total gain)")
    ax.set_title(f"Top features: {best_name}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_lgbm_feature_importance.png", dpi=150)
    plt.close(fig)

# ------------------------------------------------------------------
# 5. Save the best model
# ------------------------------------------------------------------
joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
joblib.dump(float(results.loc[best_name, "threshold"]), MODEL_DIR / "best_threshold.joblib")
print(f"\nBest model by PR-AUC: {best_name}")
print("Saved: reports/model_comparison.csv, charts 06 and 07, models/best_model.joblib")