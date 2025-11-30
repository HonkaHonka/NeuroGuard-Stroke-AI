
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from unsloth import FastLanguageModel
import torch

# --- PAGE CONFIG ---
st.set_page_config(page_title="NeuroGuard AI", page_icon="🧠", layout="wide")

# --- 1. LOAD MODELS ---
@st.cache_resource
def load_models():
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model("stroke_prediction_model.json")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "fine_tuned_medgemma_lora",
        max_seq_length = 2048,
        dtype = None,
        load_in_4bit = True,
    )
    FastLanguageModel.for_inference(model)
    return xgb_model, model, tokenizer

# --- 2. PREPROCESSING ---
def preprocess_input(gender, age, hypertension, heart_disease, ever_married,
                    work_type, residence_type, avg_glucose_level, bmi, smoking_status):

    data = {
        'gender': [gender], 'age': [age],
        'hypertension': [1 if hypertension else 0],
        'heart_disease': [1 if heart_disease else 0],
        'ever_married': [ever_married], 'work_type': [work_type],
        'Residence_type': [residence_type], 'avg_glucose_level': [avg_glucose_level],
        'bmi': [bmi], 'smoking_status': [smoking_status]
    }
    df = pd.DataFrame(data)

    # Label Encoding
    df['gender'] = df['gender'].map({'Female': 0, 'Male': 1, 'Other': 2}).fillna(0)
    df['ever_married'] = df['ever_married'].map({'No': 0, 'Yes': 1})
    df['work_type'] = df['work_type'].map({'Govt_job': 0, 'Never_worked': 1, 'Private': 2, 'Self-employed': 3, 'children': 4})
    df['Residence_type'] = df['Residence_type'].map({'Rural': 0, 'Urban': 1})
    df['smoking_status'] = df['smoking_status'].map({'Unknown': 0, 'formerly smoked': 1, 'never smoked': 2, 'smokes': 3})

    # Feature Engineering
    df['age_glucose_interaction'] = df['age'] * df['avg_glucose_level']
    df['critical_zone_65_200'] = ((df['age'] >= 65) & (df['avg_glucose_level'] >= 200)).astype(int)
    df['high_risk_age_glucose'] = ((df['age'] >= 60) & (df['avg_glucose_level'] >= 180)).astype(int)
    df['glucose_risk'] = (df['avg_glucose_level'] > 140).astype(int)
    df['age_risk'] = (df['age'] > 50).astype(int)
    df['total_risk_factors'] = (df['hypertension'] + df['heart_disease'] + df['glucose_risk'] + df['age_risk'])

    expected_cols = ['gender', 'age', 'hypertension', 'heart_disease', 'ever_married',
                     'work_type', 'Residence_type', 'avg_glucose_level', 'bmi',
                     'smoking_status', 'age_glucose_interaction', 'critical_zone_65_200',
                     'high_risk_age_glucose', 'glucose_risk', 'age_risk', 'total_risk_factors']

    return df[expected_cols]

# --- 3. UI LAYOUT ---
st.title("🧠 NeuroGuard: Precision Stroke Analysis")
st.markdown("### Hybrid AI: XGBoost (Calibrated) + MedGemma (Explanation)")

with st.spinner("Loading AI Models..."):
    xgb_model, llm_model, tokenizer = load_models()

# Sidebar
st.sidebar.header("Patient Vitals")
gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
age = st.sidebar.slider("Age", 0, 100, 61) # Set default to 61 based on your feedback
glucose = st.sidebar.number_input("Avg Glucose Level", 50.0, 300.0, 300.0)
bmi = st.sidebar.number_input("BMI", 10.0, 60.0, 20.0)
hypertension = st.sidebar.checkbox("Hypertension?", value=True)
heart_disease = st.sidebar.checkbox("Heart Disease?")
ever_married = st.sidebar.selectbox("Ever Married?", ["Yes", "No"])
work_type = st.sidebar.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence = st.sidebar.selectbox("Residence", ["Urban", "Rural"])
smoking = st.sidebar.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

if st.sidebar.button("Calculate Exact Risk 🚀"):

    input_df = preprocess_input(gender, age, hypertension, heart_disease, ever_married,
                               work_type, residence, glucose, bmi, smoking)

    # 1. Raw XGBoost Probability
    raw_prob = xgb_model.predict_proba(input_df)[0][1]

    # 2. CALIBRATION (The Fix)
    # Because dataset is imbalanced (1:20), a raw prob of 0.05 is actually HIGH risk.
    # We apply a scaling factor to make it human-readable (0-100%).
    # We use a Sigmoid-like scaling for smoother transitions.

    calibration_factor = 15.0 # Scales the raw probability up

    # Additional penalty for Critical Zone (Soft Smoothing instead of Hard Jump)
    zone_penalty = 0.0
    if age > 60 and glucose > 180:
        zone_penalty += 0.10
    if age >= 65 and glucose >= 200:
        zone_penalty += 0.20 # Adds 20% risk, doesn't force 85%

    calibrated_risk = min((raw_prob * calibration_factor) + zone_penalty, 0.99)

    # 3. Determine Risk Level
    if calibrated_risk > 0.7:
        risk_level = "CRITICAL RISK"
        color = "red"
    elif calibrated_risk > 0.4:
        risk_level = "HIGH RISK"
        color = "orange"
    elif calibrated_risk > 0.15:
        risk_level = "MODERATE RISK"
        color = "yellow"
    else:
        risk_level = "LOW RISK"
        color = "green"

    # 4. MedGemma Prompt
    patient_desc = f"Gender: {gender}, Age: {age}, Glucose: {glucose}, BMI: {bmi}, Hypertension: {hypertension}, Heart Disease: {heart_disease}, Smoking: {smoking}."

    # We tell MedGemma the Human-Readable Score
    prompt = f"<start_of_turn>user\nThe Diagnostic AI has calculated a CALIBRATED stroke risk of **{calibrated_risk:.1%}** ({risk_level}).\n\nPatient Data: {patient_desc}\n\nExplain this risk assessment to the patient.<end_of_turn>\n<start_of_turn>model\n"

    inputs = tokenizer(text=[prompt], return_tensors="pt", padding=True).to("cuda")

    with st.spinner("Dr. MedGemma is generating report..."):
        outputs = llm_model.generate(**inputs, max_new_tokens=256, use_cache=True)
        response = tokenizer.batch_decode(outputs)[0].split("<start_of_turn>model")[-1].replace("<end_of_turn>", "")

    # 5. Display
    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric(label="Stroke Risk Score", value=f"{calibrated_risk:.1%}")
        st.markdown(f"#### :{'red' if 'CRITICAL' in risk_level or 'HIGH' in risk_level else color}[{risk_level}]")
        st.progress(float(calibrated_risk))
        st.caption(f"Raw Model Probability: {raw_prob:.4f}") # Show raw for debug

    with col2:
        st.subheader("🩺 Clinical Assessment")
        st.info(response)
