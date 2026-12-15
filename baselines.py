"""
Phase 2: baseline models.

Run from the project root:
    python src/baselines.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import get_xy, load_data, time_split
from evaluate import best_f1_threshold, evaluate

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load and split by time
# ------------------------------------------------------------------
df = load_data()
train, val, test = time_split(df)
X_train, y_train = get_xy(train)
X_val, y_val = get_xy(val)
X_test, y_test = get_xy(test)

print("=" * 60)
print("TIME-BASED SPLIT")
print("=" * 60)
for name, part in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:5s}: {len(part):>7,} rows | hours "
          f"{part['Time'].min() / 3600:4.1f}-{part['Time'].max() / 3600:4.1f} | "
          f"{int(part['Class'].sum()):>3} frauds ({part['Class'].mean():.3%})")

# ------------------------------------------------------------------
# 2. Models
# ------------------------------------------------------------------
# Scaling is inside the pipeline, so it is learned from TRAIN data only.
logreg = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
iso = make_pipeline(
    StandardScaler(),
    IsolationForest(n_estimators=200, random_state=42, n_jobs=-1),
)

logreg.fit(X_train, y_train)
iso.fit(X_train)  # unsupervised: labels are NOT used


def score_logreg(X):
    return logreg.predict_proba(X)[:, 1]  # probability of fraud


def score_iso(X):
    return -iso.score_samples(X)  # higher = more anomalous


models = {
    "Logistic Regression": score_logreg,
    "Isolation Forest": score_iso,
}

# ------------------------------------------------------------------
# 3. Evaluate: threshold chosen on VALIDATION, reported on TEST
# ------------------------------------------------------------------
rows = []
curves = {}
for name, scorer in models.items():
    val_scores = scorer(X_val)
    test_scores = scorer(X_test)
    threshold = best_f1_threshold(y_val, val_scores)
    result = evaluate(y_test, test_scores, threshold)
    result["model"] = name
    rows.append(result)
    curves[name] = precision_recall_curve(y_test, test_scores)

results = pd.DataFrame(rows).set_index("model")
prevalence = y_test.mean()

print("\n" + "=" * 60)
print("TEST SET RESULTS")
print("=" * 60)
print(f"Random-guess PR-AUC (= fraud rate in test): {prevalence:.4f}\n")
print(results[["pr_auc", "roc_auc", "precision", "recall", "f2"]].round(3).to_string())
print()
for name, r in results.iterrows():
    print(f"{name}: flagged {int(r['flagged']):,} transactions, "
          f"caught {int(r['frauds_caught'])} of {int(r['frauds_total'])} frauds")

results.round(4).to_csv("reports/baseline_results.csv")

# ------------------------------------------------------------------
# 4. Precision-Recall curves
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
for name, (p, r, _) in curves.items():
    ax.plot(r, p, label=f"{name} (PR-AUC {results.loc[name, 'pr_auc']:.2f})")
ax.axhline(prevalence, color="gray", linestyle="--", label="Random guess")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall curves (test set)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "05_baseline_pr_curves.png", dpi=150)
plt.close(fig)
print(f"\nSaved: {FIG_DIR / '05_baseline_pr_curves.png'}")
print("Saved: reports/baseline_results.csv")