"""
Streamlit demo.

Run from the project root:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from app.scoring import FEATURES, explain, load_bundle, load_sample, score  # noqa: E402

st.set_page_config(page_title="Fraud Detection Demo", page_icon="🔍", layout="wide")


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_sample():
    return load_sample()


bundle = get_bundle()
sample = get_sample()
threshold = bundle["threshold"]

st.title("🔍 Credit Card Fraud Detection")
st.write(
    "A LightGBM model trained on 60% of  284,807 real card transactions (0.17% fraud). "
    "The decision threshold was chosen to minimize business cost, "
    "not to maximize accuracy."
)

with st.sidebar:
    st.header("About")
    st.write(
        "- Data: Kaggle credit card fraud dataset\n"
        "- Features V1-V28 are anonymized (PCA)\n"
        "- Trained on the earliest 60% of transactions, tested on the latest 20%\n"
        "- Probabilities are calibrated"
    )
    st.metric("Decision threshold", f"{threshold:.3f}")
    st.caption("Transactions scoring above this are flagged for review.")

tab_single, tab_batch = st.tabs(["Score one transaction", "Score a CSV file"])

# ------------------------------------------------------------------
# Tab 1: one transaction
# ------------------------------------------------------------------
with tab_single:
    st.write("These are real transactions the model never saw during training.")
    c1, c2, _ = st.columns([1, 1, 4])
    if "row" not in st.session_state:
        st.session_state.row = int(sample.index[sample["Class"] == 1][0])
    if c1.button("🎲 Random fraud"):
        st.session_state.row = int(sample.index[sample["Class"] == 1].to_series().sample(1).iloc[0])
    if c2.button("🎲 Random normal"):
        st.session_state.row = int(sample.index[sample["Class"] == 0].to_series().sample(1).iloc[0])

    row = sample.iloc[[st.session_state.row]]
    prob = float(score(bundle, row)[0])
    amount = float(row["Amount"].iloc[0])
    flagged = prob >= threshold

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraud probability", f"{prob:.1%}")
    m2.metric("Amount", f"{amount:,.2f}")
    m3.metric("Expected loss if ignored", f"{prob * amount:,.2f}")
    m4.metric("Decision", "🚩 Flag for review" if flagged else "✅ Approve")

    st.subheader("Why did the model decide this?")
    reasons = pd.DataFrame(explain(bundle, row, top=8)[0]).set_index("feature")
    st.bar_chart(reasons["contribution"])
    st.caption(
        "Positive bars push toward fraud, negative bars toward normal "
        "(SHAP values in log-odds). The V features are anonymized, "
        "so only their relative influence is meaningful here."
    )

    if st.checkbox("Reveal the true label"):
        actual = "FRAUD" if int(row["Class"].iloc[0]) == 1 else "normal"
        correct = flagged == (actual == "FRAUD")
        st.write(f"This transaction was actually **{actual}**. "
                 f"The model was **{'right' if correct else 'wrong'}**.")

# ------------------------------------------------------------------
# Tab 2: batch scoring
# ------------------------------------------------------------------
with tab_batch:
    st.write("Upload a CSV with columns V1-V28 and Amount to score many transactions.")
    st.download_button(
        "Download an example file",
        sample.drop(columns="Class").head(50).to_csv(index=False),
        file_name="example_transactions.csv",
    )
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        data = pd.read_csv(upload)
        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif (data["Amount"] < 0).any():
            st.error("Amount must be non-negative.")
        else:
            data["fraud_probability"] = score(bundle, data)
            data["flag_for_review"] = data["fraud_probability"] >= threshold
            st.success(f"Scored {len(data):,} transactions, "
                       f"flagged {int(data['flag_for_review'].sum()):,}.")
            st.dataframe(data.sort_values("fraud_probability", ascending=False).head(100))
            st.download_button("Download results", data.to_csv(index=False),
                               file_name="scored_transactions.csv")