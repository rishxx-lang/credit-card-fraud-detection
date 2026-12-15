"""
Phase 4: calibration, cost-based decisions, SHAP explanations, error analysis.

Run from the project root:
    python src/analysis.py

Story of this script:
  1. Train the LightGBM model (same settings as Phase 3, 'plain' version).
  2. Calibrate its probabilities so that "0.30" really means "about 30% fraud".
  3. Choose the decision threshold by BUSINESS COST, not by F1.
  4. Explain predictions with SHAP.
  5. Study the frauds the model misses.

Everything is fitted on TRAIN or VALIDATION. TEST is only used to report.
"""

import warnings
from pathlib import Path
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from data import get_xy, load_data, time_split
from evaluate import best_f1_threshold

warnings.filterwarnings("ignore", message=".*eval_set.*")
warnings.filterwarnings("ignore", message=".*TreeExplainer shap values output.*")

# ------------------------------------------------------------------
# BUSINESS ASSUMPTIONS (change these and re-run; state them in your README)
# ------------------------------------------------------------------
# - A missed fraud costs the transaction amount (money lost).
# - A false alarm costs a fixed amount (analyst review time, customer friction).
FALSE_ALARM_COST = 5.0

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 1. Data and model
# ------------------------------------------------------------------
df = load_data()
train, val, test = time_split(df)
X_train, y_train = get_xy(train)
X_val, y_val = get_xy(val)
X_test, y_test = get_xy(test)
amount_val = val["Amount"].to_numpy()
amount_test = test["Amount"].to_numpy()

model = lgb.LGBMClassifier(
    n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=42, n_jobs=-1, verbose=-1,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(100, verbose=False)],
)
raw_val = model.predict_proba(X_val)[:, 1]
raw_test = model.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------------
# 2. Calibration (Platt scaling, fitted on VALIDATION)
# ------------------------------------------------------------------
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(logit(raw_val), y_val)
cal_val = calibrator.predict_proba(logit(raw_val))[:, 1]
cal_test = calibrator.predict_proba(logit(raw_test))[:, 1]

print("=" * 66)
print("1. CALIBRATION (lower Brier score = better probabilities)")
print("=" * 66)
print(f"Brier score on test, raw model:        {brier_score_loss(y_test, raw_test):.6f}")
print(f"Brier score on test, calibrated model: {brier_score_loss(y_test, cal_test):.6f}")

fig, ax = plt.subplots(figsize=(5.5, 5))
for label, probs in [("Raw", raw_test), ("Calibrated", cal_test)]:
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=8, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", label=label)
ax.plot([1e-5, 1], [1e-5, 1], "--", color="gray", label="Perfect")
ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=1e-4)
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Observed fraud rate")
ax.set_title("Calibration (test set)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "08_calibration.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 3. Cost-based threshold
# ------------------------------------------------------------------
def total_cost(y, flagged, amount):
    """Money lost on missed frauds + fixed cost per false alarm."""
    missed = amount[(y == 1) & ~flagged].sum()
    false_alarms = ((y == 0) & flagged).sum()
    return missed + FALSE_ALARM_COST * false_alarms


def cost_optimal_threshold(y, scores, amount):
    """Sweep every possible threshold and return the one with the lowest cost.

    Flagging the top-k transactions: cost = FALSE_ALARM_COST * (normals among
    them) + (fraud money NOT among them). Uses cumulative sums, so it is fast.
    """
    order = np.argsort(-scores)
    s, yy, aa = scores[order], y[order], amount[order]
    false_alarms = np.cumsum(yy == 0)
    caught = np.cumsum(aa * (yy == 1))
    total_fraud = (amount * (y == 1)).sum()
    cost = FALSE_ALARM_COST * false_alarms + (total_fraud - caught)
    best = int(np.argmin(cost))
    if cost[best] >= total_fraud:  # flagging nothing is cheaper
        return np.inf, cost, s
    return s[best], cost, s


thr_cost, val_cost_curve, val_sorted = cost_optimal_threshold(y_val, cal_val, amount_val)
thr_f1 = best_f1_threshold(y_val, cal_val)

policies = {
    "Flag nothing": np.zeros(len(y_test), dtype=bool),
    "Flag everything": np.ones(len(y_test), dtype=bool),
    f"F1-optimal threshold ({thr_f1:.3f})": cal_test >= thr_f1,
    f"Cost-optimal threshold ({thr_cost:.3f})": cal_test >= thr_cost,
    "Amount-aware rule (p x Amount > cost)": cal_test * amount_test > FALSE_ALARM_COST,
}

rows = []
for name, flagged in policies.items():
    rows.append({
        "policy": name,
        "flagged": int(flagged.sum()),
        "frauds_caught": int((flagged & (y_test == 1)).sum()),
        "false_alarms": int((flagged & (y_test == 0)).sum()),
        "total_cost": total_cost(y_test, flagged, amount_test),
    })
cost_table = pd.DataFrame(rows).set_index("policy")
baseline_cost = cost_table.loc["Flag nothing", "total_cost"]
cost_table["saved_vs_no_model"] = baseline_cost - cost_table["total_cost"]

print("\n" + "=" * 66)
print(f"2. COST-BASED DECISIONS (false alarm = {FALSE_ALARM_COST:g}, missed fraud = its amount)")
print("=" * 66)
print(f"Frauds in test set: {int(y_test.sum())}, "
      f"total fraud amount: {amount_test[y_test == 1].sum():,.0f}\n")
print(cost_table.round(1).to_string())
cost_table.round(2).to_csv("reports/cost_comparison.csv")

# Cost vs number of transactions flagged (validation)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
k = np.arange(1, len(val_cost_curve) + 1)
ax.plot(k, val_cost_curve)
ax.axhline((amount_val * (y_val == 1)).sum(), color="gray", linestyle="--",
           label="Flag nothing")
ax.set_xscale("log")
ax.set_xlabel("Transactions flagged (top-k by score, log scale)")
ax.set_ylabel("Total cost on validation set")
ax.set_title("Where the cost-optimal threshold comes from")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "09_cost_curve.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------
# 4. SHAP explanations (all test frauds + a sample of normal transactions)
# ------------------------------------------------------------------
rng = np.random.default_rng(42)
fraud_idx = np.where(y_test == 1)[0]
normal_idx = rng.choice(np.where(y_test == 0)[0], size=min(1500, (y_test == 0).sum()),
                        replace=False)
shap_idx = np.concatenate([fraud_idx, normal_idx])
X_shap = X_test.iloc[shap_idx]

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_shap)
if isinstance(sv, list):          # older SHAP versions return one array per class
    sv = sv[1]
elif sv.ndim == 3:
    sv = sv[:, :, 1]
base = np.ravel(explainer.expected_value)[-1]

plt.figure()
shap.summary_plot(sv, X_shap, show=False, max_display=12)
plt.tight_layout()
plt.savefig(FIG_DIR / "10_shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()

# Waterfall for the highest-scoring fraud the cost policy actually caught
cost_flagged = policies[f"Cost-optimal threshold ({thr_cost:.3f})"]
caught_in_shap = [i for i, j in enumerate(shap_idx) if y_test[j] == 1 and cost_flagged[j]]
if caught_in_shap:
    pick = max(caught_in_shap, key=lambda i: cal_test[shap_idx[i]])
    plt.figure()
    shap.plots.waterfall(
        shap.Explanation(values=sv[pick], base_values=base,
                         data=X_shap.iloc[pick].values, feature_names=list(X_shap.columns)),
        show=False, max_display=10,
    )
    plt.savefig(FIG_DIR / "11_shap_one_fraud.png", dpi=150, bbox_inches="tight")
    plt.close()

top = pd.Series(np.abs(sv).mean(axis=0), index=X_shap.columns).sort_values(ascending=False)
print("\n" + "=" * 66)
print("3. MOST IMPORTANT FEATURES (mean |SHAP|)")
print("=" * 66)
print(top.head(8).round(3).to_string())

# ------------------------------------------------------------------
# 5. Error analysis: which frauds do we miss?
# ------------------------------------------------------------------
is_fraud = y_test == 1
missed = is_fraud & ~cost_flagged
caught = is_fraud & cost_flagged

print("\n" + "=" * 66)
print("4. ERROR ANALYSIS (cost-optimal policy)")
print("=" * 66)
print(f"Caught {caught.sum()} frauds, missed {missed.sum()} frauds.")
print(f"Median amount  - caught: {np.median(amount_test[caught]) if caught.any() else float('nan'):.2f}"
      f" | missed: {np.median(amount_test[missed]) if missed.any() else float('nan'):.2f}")
print(f"Money lost to missed frauds: {amount_test[missed].sum():,.2f} "
      f"({amount_test[missed].sum() / amount_test[is_fraud].sum():.1%} of all fraud money)")

missed_df = test.loc[missed, ["Time", "Amount"]].copy()
missed_df["fraud_probability"] = cal_test[missed]
missed_df["hour"] = (missed_df["Time"] / 3600).round(1)
missed_df = missed_df.sort_values("fraud_probability", ascending=False)
missed_df.drop(columns="Time").round(4).to_csv("reports/missed_frauds.csv")
print("\nMissed frauds, closest to being caught first:")
print(missed_df[["hour", "Amount", "fraud_probability"]].head(10).round(3).to_string())

print("\nSaved: reports/cost_comparison.csv, reports/missed_frauds.csv, charts 08-11")
# ------------------------------------------------------------------
# 6. Save everything the web apps need (Phase 5)
# ------------------------------------------------------------------
ART_DIR = Path("app/artifacts")
ART_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "calibrator": calibrator,
        "threshold": float(thr_cost),
        "false_alarm_cost": FALSE_ALARM_COST,
    },
    ART_DIR / "fraud_model.joblib",
)

# Small sample of real test transactions for the demo (all frauds + 300 normals).
sample_idx = np.concatenate(
    [fraud_idx, rng.choice(np.where(y_test == 0)[0], size=300, replace=False)]
)
sample = test.iloc[sample_idx][[f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]]
sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)
sample.to_csv(ART_DIR / "sample_transactions.csv", index=False)
print(f"Saved: {ART_DIR / 'fraud_model.joblib'} and sample_transactions.csv ({len(sample)} rows)")