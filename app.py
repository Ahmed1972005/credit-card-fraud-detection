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

amount = st.number_input(
    "Transaction Amount", min_value=0.0, value=120.0, step=10.0
)
hour = st.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=14)
v1 = st.number_input("V1", value=0.0, step=0.5)
v2 = st.number_input("V2", value=0.0, step=0.5)

if st.button("Check Risk"):
  data = {col: 0.0 for col in config["feature_cols"]}
  if "V1" in data:
    data["V1"] = v1
  if "V2" in data:
    data["V2"] = v2
  if "Amount" in data:
    data["Amount"] = amount
  if "Hour" in data:
    data["Hour"] = hour
  if "Log_Amount" in data:
    data["Log_Amount"] = float(np.log1p(amount))

  df_row = pd.DataFrame([data])[config["feature_cols"]]
  scale_cols = [c for c in config.get("scale_cols", []) if c in df_row.columns]
  if scale_cols:
    df_row[scale_cols] = scaler.transform(df_row[scale_cols])

  prob = float(model.predict_proba(df_row)[:, 1][0])
  threshold = float(config.get("threshold", 0.5))

  st.metric("Fraud Probability", f"{prob:.2%}")
  if prob >= threshold:
    st.error(f"Alert: High fraud risk (threshold: {threshold:.2f})")
  else:
    st.success(f"Transaction looks normal (threshold: {threshold:.2f})")
