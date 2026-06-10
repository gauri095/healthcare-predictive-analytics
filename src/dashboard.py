import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("models/disease_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(
    page_title="Disease Prediction System",
    layout="wide"
)

st.title("🏥 Healthcare Disease Prediction")

st.markdown(
    "Predict diabetes risk using machine learning."
)

# Input fields
pregnancies = st.number_input(
    "Pregnancies",
    min_value=0
)

glucose = st.number_input(
    "Glucose"
)

blood_pressure = st.number_input(
    "Blood Pressure"
)

skin_thickness = st.number_input(
    "Skin Thickness"
)

insulin = st.number_input(
    "Insulin"
)

bmi = st.number_input(
    "BMI"
)

dpf = st.number_input(
    "Diabetes Pedigree Function"
)

age = st.number_input(
    "Age"
)

if st.button("Predict Risk"):

    patient = np.array([
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        dpf,
        age
    ]).reshape(1, -1)

    patient_scaled = scaler.transform(patient)

    prediction = model.predict(
        patient_scaled
    )[0]

    probability = model.predict_proba(
        patient_scaled
    )[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Risk Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.error(
            "High Risk of Diabetes"
        )
    else:
        st.success(
            "Low Risk of Diabetes"
        )