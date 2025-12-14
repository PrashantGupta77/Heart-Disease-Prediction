import streamlit as st
import numpy as np
import pickle
import pandas as pd

# -------------------------------
# Load Model & Scaler
# -------------------------------
model = pickle.load(open("heart_knn_model.pkl", "rb"))
scaler = pickle.load(open("heart_scaler.pkl", "rb"))

st.set_page_config(page_title="Heart Disease Prediction", layout="centered")

st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details to predict heart disease.")

# -------------------------------
# User Inputs
# -------------------------------
st.subheader("Patient Information")

age = st.slider("Age", 20, 80, 45)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
thalach = st.slider("Maximum Heart Rate (thalach)", 70, 210, 150)
exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope of Peak Exercise ST Segment", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (thal)", [0, 1, 2, 3])

# Encode categorical fields
sex = 1 if sex == "Male" else 0
exang = 1 if exang == "Yes" else 0

# -------------------------------
# Prepare Input Data
# -------------------------------
input_data = np.array([[ 
    age, sex, cp, thalach, exang,
    oldpeak, slope, ca, thal
]])

input_scaled = scaler.transform(input_data)

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict"):
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ No Heart Disease Detected")

    st.write("### Input Summary")
    df = pd.DataFrame(input_data, columns=[
        'age','sex','cp','thalach','exang',
        'oldpeak','slope','ca','thal'
    ])
    st.dataframe(df)
