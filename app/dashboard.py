import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

DEFAULT_MODEL_PATH = Path("models/ctr_model.pkl")
DEFAULT_METRICS_PATH = Path("outputs/metrics.json")
DEFAULT_SAMPLE_DATA_PATH = Path("data/ctr_logs.csv")


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


@st.cache_data
def load_metrics(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_sample_data(path: Path, nrows: int = 5000):
    if not path.exists():
        return None
    df = pd.read_csv(path, nrows=nrows)
    return df


def main():
    st.title("CTR Prediction Dashboard (Appier-style Demo)")
    st.write(
        """
        This dashboard demonstrates a **click-through rate (CTR) prediction model**.

        It mimics a typical Ad Cloud / RTB use case:

        - Input: impression-level logs (device, geo, price, position,...)
        - Output: probability that the user will click (`P(click | impression)`)
        """
    )

    model_path = st.sidebar.text_input(
        "Model path", value=str(DEFAULT_MODEL_PATH)
    )
    metrics_path = st.sidebar.text_input(
        "Metrics path", value=str(DEFAULT_METRICS_PATH)
    )
    sample_data_path = st.sidebar.text_input(
        "Sample data path", value=str(DEFAULT_SAMPLE_DATA_PATH)
    )

    model_file = Path(model_path)
    metrics_file = Path(metrics_path)
    data_file = Path(sample_data_path)

    if not model_file.exists():
        st.error(f"Model file not found: {model_file}")
        st.stop()

    model = load_model(model_file)
    metrics = load_metrics(metrics_file)
    df_sample = load_sample_data(data_file)

    st.subheader("Model Performance (Validation)")
    if metrics is None:
        st.warning("No metrics file found yet. Train the model first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("LogLoss", f"{metrics.get('logloss', 0.0):.4f}")
        col2.metric("ROC AUC", f"{metrics.get('roc_auc', 0.0):.4f}")
        col3.metric("Brier Score", f"{metrics.get('brier', 0.0):.4f}")
        col4.metric("Accuracy", f"{metrics.get('accuracy', 0.0):.4f}")

    st.subheader("Predict CTR for a Hypothetical Impression")

    devices = ["mobile", "desktop", "tablet"]
    oses = ["android", "ios", "windows", "macos"]
    countries = ["TW", "JP", "US", "SG", "ID"]
    slots = ["banner", "native", "video"]

    with st.form("ctr_form"):
        col_a, col_b = st.columns(2)
        device = col_a.selectbox("Device", devices)
        os = col_b.selectbox("OS", oses)
        country = col_a.selectbox("Country", countries)
        slot = col_b.selectbox("Slot", slots)
        hour = col_a.slider("Hour of day (0-23)", 0, 23, 20)
        position = col_b.slider("Ad position (1=top)", 1, 5, 1)
        bid_price = col_a.number_input("Bid price", min_value=0.01, max_value=5.0, value=1.2, step=0.05)
        floor_price = col_b.number_input("Floor price", min_value=0.01, max_value=3.0, value=0.5, step=0.05)

        submitted = st.form_submit_button("Predict CTR")

    if submitted:
        sample = {
            "ad_id": 123,
            "campaign_id": 10,
            "user_id": 999,
            "device": device,
            "os": os,
            "country": country,
            "slot": slot,
            "hour": hour,
            "bid_price": bid_price,
            "floor_price": floor_price,
            "position": position,
        }
        X = pd.DataFrame([sample])
        proba = model.predict_proba(X)[:, 1][0]
        st.success(f"Estimated CTR: {proba*100:.2f}%")

    st.subheader("Distribution of Predicted CTR (Sample Data)")
    if df_sample is None:
        st.info("No sample data found yet. Generate data first.")
    else:
        feature_cols = [c for c in df_sample.columns if c not in ["clicked", "click_proba_latent"]]
        X_sample = df_sample[feature_cols]
        proba_sample = model.predict_proba(X_sample)[:, 1]
        df_plot = pd.DataFrame({"predicted_ctr": proba_sample})
        st.bar_chart(df_plot["predicted_ctr"].value_counts(bins=20, sort=False))


if __name__ == "__main__":
    main()
