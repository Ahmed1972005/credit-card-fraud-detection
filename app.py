import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Check", layout="centered")
st.title("Credit Card Fraud Check")
st.caption("Powered by the trained XGBoost fraud detection model")


@st.cache_resource
def load_artifacts():
    model = joblib.load("fraud_xgb_model.joblib")
    scaler = joblib.load("fraud_robust_scaler.joblib")
    with open("fraud_model_config.json", "r") as f:
        config = json.load(f)
    return model, scaler, config


model, scaler, config = load_artifacts()
feature_cols = config["feature_cols"]
scale_cols = config.get("scale_cols", [])
threshold = float(config.get("threshold", 0.4))

if "inputs" not in st.session_state:
    st.session_state.inputs = {col: 0.0 for col in feature_cols}
    st.session_state.inputs["Amount"] = 120.0
    st.session_state.inputs["Hour"] = 14
    st.session_state.inputs["Log_Amount"] = float(np.log1p(120.0))

col_b1, col_b2, col_b3 = st.columns(3)

if col_b1.button("Load Normal Sample"):
    st.session_state.inputs = {col: 0.0 for col in feature_cols}
    st.session_state.inputs["Amount"] = 45.0
    st.session_state.inputs["Hour"] = 15
    st.session_state.inputs["Log_Amount"] = float(np.log1p(45.0))
    st.rerun()

if col_b2.button("Load High-Risk Sample"):
    # قيم قريبة من الأنماط الأكثر تأثيراً في الموديل (V14, V4, V12)
    st.session_state.inputs = {col: 0.0 for col in feature_cols}
    for k, v in {
        "V14": -8.0,
        "V4": 5.0,
        "V12": -6.0,
        "V10": -5.0,
        "Amount": 250.0,
        "Hour": 2,
    }.items():
        if k in st.session_state.inputs:
            st.session_state.inputs[k] = v
    if "Log_Amount" in st.session_state.inputs:
        st.session_state.inputs["Log_Amount"] = float(np.log1p(250.0))
    st.rerun()

if col_b3.button("Reset Zeros"):
    st.session_state.inputs = {col: 0.0 for col in feature_cols}
    st.rerun()

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=float(st.session_state.inputs.get("Amount", 120.0)),
    step=10.0,
)
hour = st.slider(
    "Hour of Day (0-23)",
    min_value=0,
    max_value=23,
    value=int(st.session_state.inputs.get("Hour", 14)),
)
v14 = st.number_input(
    "V14 (Top fraud indicator)",
    value=float(st.session_state.inputs.get("V14", 0.0)),
    step=0.5,
)
v4 = st.number_input(
    "V4",
    value=float(st.session_state.inputs.get("V4", 0.0)),
    step=0.5,
)
v12 = st.number_input(
    "V12",
    value=float(st.session_state.inputs.get("V12", 0.0)),
    step=0.5,
)

if st.button("Check Risk"):
    row = st.session_state.inputs.copy()
    if "Amount" in row:
        row["Amount"] = amount
    if "Hour" in row:
        row["Hour"] = hour
    if "Log_Amount" in row:
        row["Log_Amount"] = float(np.log1p(amount))
    if "V14" in row:
        row["V14"] = v14
    if "V4" in row:
        row["V4"] = v4
    if "V12" in row:
        row["V12"] = v12

    df_row = pd.DataFrame([row])[feature_cols].copy()
    valid_scale = [c for c in scale_cols if c in df_row.columns]
    if valid_scale:
        df_row[valid_scale] = scaler.transform(df_row[valid_scale])

    prob = float(model.predict_proba(df_row)[:, 1][0])

    st.metric("Fraud Probability", f"{prob:.4%}")
    if prob >= threshold:
        st.error(f"Alert: High fraud risk (threshold: {threshold:.2f})")
    else:
        st.success(f"Transaction looks normal (threshold: {threshold:.2f})")
