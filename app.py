import numpy as np
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(page_title="Credit Card Fraud Check", layout="centered")
st.title("Credit Card Fraud Check")
st.caption("Interactive demo for credit card transaction risk scoring")


@st.cache_resource
def load_demo_model():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(1000, 30))
    y = ((X[:, 0] > 1.8) & (X[:, 1] < -1.2)).astype(int)
    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X, y)
    return model


model = load_demo_model()

amount = st.number_input(
    "Transaction Amount", min_value=0.0, value=120.0, step=10.0
)
hour = st.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=14)
v1 = st.number_input("V1", value=0.0, step=0.5)
v2 = st.number_input("V2", value=0.0, step=0.5)

if st.button("Check Risk"):
    row = np.zeros((1, 30))
    row[0, 0] = v1
    row[0, 1] = v2
    row[0, 28] = hour
    row[0, 29] = np.log1p(amount)
    prob = float(model.predict_proba(row)[:, 1][0])
    st.metric("Fraud Probability", f"{prob:.1%}")
    if prob >= 0.5:
        st.error("Alert: High fraud risk")
    else:
        st.success("Transaction looks normal")
