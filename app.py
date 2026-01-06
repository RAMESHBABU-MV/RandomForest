import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Breast Cancer Prediction")

# Load artifacts
model = joblib.load("breast_cancer_rf_model.pkl")
le = joblib.load("label_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

st.title("Breast Cancer Prediction (Random Forest)")

st.write("Enter feature values:")

# Create inputs dynamically for ALL features
input_dict = {}
for feature in feature_names:
    input_dict[feature] = st.number_input(feature, value=0.0)

# Convert to DataFrame (this is critical)
input_df = pd.DataFrame([input_dict])

if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df).max()

    result = le.inverse_transform([prediction])[0]

    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {probability:.2%}")
