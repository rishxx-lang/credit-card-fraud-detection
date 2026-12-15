"""Loading the data and splitting it by TIME (never randomly)."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/raw/creditcard.csv")
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]


def load_data(path=DATA_PATH):
    """Load the CSV and sort it by time so the split below is chronological."""
    df = pd.read_csv(path)
    return df.sort_values("Time").reset_index(drop=True)


def time_split(df, train_frac=0.6, val_frac=0.2):
    """Chronological split: train = earliest, validation = middle, test = latest.

    Fraud patterns drift over time, so the model must be tested on data that
    comes AFTER what it trained on, exactly like real deployment.
    """
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return df.iloc[:i_train].copy(), df.iloc[i_train:i_val].copy(), df.iloc[i_val:].copy()


def get_xy(df):
    """Return features X and labels y.

    - 'Time' is dropped: it is a position in the 48-hour window, and a model
      using it would learn nothing that transfers to new data.
    - 'Amount' is log-transformed because it is extremely right-skewed.
    """
    X = df[FEATURES].copy()
    X["Amount"] = np.log1p(X["Amount"])
    return X, df["Class"].to_numpy()