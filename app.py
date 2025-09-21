import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json

st.set_page_config(page_title="Cardio Risk Predictor", page_icon="❤️", layout="centered")

MODEL_PATH = "models/cardio_pipeline.pkl"
SCHEMA_PATH = "models/cardio_schema.json"

st.title("Cardiovascular Risk Prediction")
st.write("Provide the details below and click Predict.")

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please upload 'models/cardio_pipeline.pkl' to the repository."
    )
    st.stop()

# Load model
try:
    pipe = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Failed to load model pipeline: {e}")
    st.stop()

# Load schema if present
expected_columns = None
if os.path.exists(SCHEMA_PATH):
    try:
        with open(SCHEMA_PATH, "r") as f:
            schema = json.load(f)
            expected_columns = schema.get("expected_columns", None)
    except Exception:
        expected_columns = None

# If schema missing, fall back to the known list used during training:
if expected_columns is None:
    expected_columns = [
        "age", "height", "weight", "ap_hi", "ap_lo", "bmi", "pulse_pressure",
        "gender", "cholesterol", "gluc", "smoke", "alco", "active"
    ]

# Sidebar help
with st.sidebar:
    st.header("Input Guide")
    st.markdown("""
- Age: years (the app converts to days internally).
- Gender: 1 = female, 2 = male.
- Cholesterol, Glucose: 1 = normal, 2 = above normal, 3 = well above normal.
- Smoke/Alco/Active: 0 = No, 1 = Yes.
- Height in cm, Weight in kg.
- Blood pressure: systolic (ap_hi) and diastolic (ap_lo).
""")

# Collect inputs
col1, col2 = st.columns(2)
with col1:
    age_years = st.number_input("Age (years)", min_value=1, max_value=120, value=45, step=1)
    gender = st.selectbox("Gender (1=female, 2=male)", options=[1, 2], index=1)
    height = st.number_input("Height (cm)", min_value=120, max_value=220, value=170, step=1)
    weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
    ap_hi = st.number_input("Systolic BP (ap_hi)", min_value=80, max_value=250, value=130, step=1)
with col2:
    ap_lo = st.number_input("Diastolic BP (ap_lo)", min_value=40, max_value=180, value=80, step=1)
    cholesterol = st.selectbox("Cholesterol (1-3)", options=[1, 2, 3], index=0)
    gluc = st.selectbox("Glucose (1-3)", options=[1, 2, 3], index=0)
    smoke = st.selectbox("Smoke (0/1)", options=[0, 1], index=0)
    alco = st.selectbox("Alcohol (0/1)", options=[0, 1], index=0)
    active = st.selectbox("Physically Active (0/1)", options=[1, 0], index=0)

# Prepare row with exact training schema
age_days = int(age_years * 365)
bmi = float(weight) / ((float(height) / 100.0) ** 2)
bmi = float(np.clip(bmi, 10, 60))
ap_hi_c = int(np.clip(ap_hi, 80, 250))
ap_lo_c = int(np.clip(ap_lo, 40, 180))
if ap_lo_c > ap_hi_c:
    ap_hi_c, ap_lo_c = ap_lo_c, ap_hi_c
pulse_pressure = ap_hi_c - ap_lo_c

raw = {
    "age": age_days,
    "height": int(height),
    "weight": float(weight),
    "ap_hi": ap_hi_c,
    "ap_lo": ap_lo_c,
    "bmi": bmi,
    "pulse_pressure": pulse_pressure,
    "gender": int(gender),
    "cholesterol": int(cholesterol),
    "gluc": int(gluc),
    "smoke": int(smoke),
    "alco": int(alco),
    "active": int(active),
}

# Create DataFrame with exact columns/order to avoid "columns are missing"
input_df = pd.DataFrame([raw], columns=expected_columns)

st.subheader("Preview of Inputs")
st.dataframe(input_df)

if st.button("Predict"):
    try:
        proba = pipe.predict_proba(input_df)[0, 1]
        pred = int(proba >= 0.5)
        label = "At Risk" if pred == 1 else "Lower Risk"
        st.success(f"Prediction: {label}")
        st.write(f"Estimated probability of cardio disease: {proba:.3f}")
        st.caption("This is not medical advice.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
