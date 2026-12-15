"""
Phase 1: Exploratory Data Analysis for the credit card fraud project.

Run from the project root:
    python src/eda.py

Expects: data/creditcard.csv
Saves charts to: reports/figures/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = Path("data/raw/creditcard.csv")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------------
# 1. Basic overview
# ---------------------------------------------------------------
print("=" * 60)
print("1. OVERVIEW")
print("=" * 60)
print(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Time span: {df['Time'].max() / 3600:.1f} hours")

# ---------------------------------------------------------------
# 2. Class imbalance
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("2. CLASS IMBALANCE")
print("=" * 60)
counts = df["Class"].value_counts()
fraud_rate = df["Class"].mean()
print(counts.to_string())
print(f"Fraud rate: {fraud_rate:.4%}")
print(f"Imbalance ratio: 1 fraud per {int(counts[0] / counts[1])} normal transactions")

# Why accuracy is useless: a model that always predicts "not fraud"
dumb_accuracy = 1 - fraud_rate
print(f"\nA model that ALWAYS predicts 'not fraud' has accuracy: {dumb_accuracy:.4%}")
print("...and catches 0 frauds. That is why we will not use accuracy.")

fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["Normal", "Fraud"], [counts[0], counts[1]], color=["#4c72b0", "#c44e52"])
ax.set_yscale("log")
ax.set_ylabel("Number of transactions (log scale)")
ax.set_title("Class imbalance")
for i, v in enumerate([counts[0], counts[1]]):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_class_balance.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# 3. Transaction amounts
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("3. AMOUNT BY CLASS")
print("=" * 60)
print(df.groupby("Class")["Amount"].describe().round(2).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.logspace(-1, np.log10(df["Amount"].max() + 1), 50)
ax.hist(df.loc[df.Class == 0, "Amount"] + 0.1, bins=bins, alpha=0.6,
        density=True, label="Normal", color="#4c72b0")
ax.hist(df.loc[df.Class == 1, "Amount"] + 0.1, bins=bins, alpha=0.6,
        density=True, label="Fraud", color="#c44e52")
ax.set_xscale("log")
ax.set_xlabel("Amount (log scale)")
ax.set_ylabel("Density")
ax.set_title("Transaction amount distribution")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "02_amount_distribution.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# 4. Time patterns
# ---------------------------------------------------------------
# 'Time' = seconds since the first transaction (about 48 hours of data)
df["Hour"] = (df["Time"] // 3600).astype(int)
hourly = df.groupby("Hour").agg(total=("Class", "size"), frauds=("Class", "sum"))
hourly["fraud_rate"] = hourly["frauds"] / hourly["total"]

print("\n" + "=" * 60)
print("4. TIME PATTERNS")
print("=" * 60)
print("Hours with highest fraud rate:")
print(hourly.sort_values("fraud_rate", ascending=False).head(5).round(4).to_string())

fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].bar(hourly.index, hourly["total"], color="#4c72b0")
axes[0].set_ylabel("Transactions")
axes[0].set_title("Volume and fraud rate by hour since start")
axes[1].bar(hourly.index, hourly["fraud_rate"] * 100, color="#c44e52")
axes[1].set_ylabel("Fraud rate (%)")
axes[1].set_xlabel("Hour since first transaction")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_time_patterns.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# 5. Which features separate fraud from normal?
# ---------------------------------------------------------------
feature_cols = [c for c in df.columns if c.startswith("V")]
corr = df[feature_cols + ["Class"]].corr()["Class"].drop("Class")
top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(10)

print("\n" + "=" * 60)
print("5. FEATURES MOST CORRELATED WITH FRAUD")
print("=" * 60)
print(top.round(3).to_string())

fig, ax = plt.subplots(figsize=(6, 4))
top.sort_values().plot(kind="barh", ax=ax,
                       color=["#c44e52" if v > 0 else "#4c72b0" for v in top.sort_values()])
ax.set_xlabel("Correlation with Class")
ax.set_title("Top 10 features correlated with fraud")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_top_correlations.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# Summary for your README
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("KEY FACTS FOR YOUR README")
print("=" * 60)
print(f"- {len(df):,} transactions over {df['Time'].max() / 3600:.0f} hours")
print(f"- {counts[1]} frauds ({fraud_rate:.3%}), extreme class imbalance")
print(f"- Accuracy of 'always not fraud': {dumb_accuracy:.3%} -> useless metric")
print(f"- Median amount: normal ${df.loc[df.Class == 0, 'Amount'].median():.2f}, "
      f"fraud ${df.loc[df.Class == 1, 'Amount'].median():.2f}")
print(f"\nCharts saved to: {FIG_DIR.resolve()}")