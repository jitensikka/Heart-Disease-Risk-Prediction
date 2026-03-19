import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Heart Disease Predictor")

df = pd.read_csv("dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

model = LogisticRegression(max_iter=5000)
model.fit(X, y)

st.title("Heart Disease Risk Prediction System")

age = st.number_input("Age", 1, 120, 45)
chol = st.number_input("Cholesterol (mg/dL)", 100, 400, 200)
bp = st.number_input("Blood Pressure (mmHg)", 80, 200, 120)
cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
hr = st.number_input("Max Heart Rate", 60, 220, 150)
angina = st.selectbox("Exercise Induced Angina (0 = No, 1 = Yes)", [0,1])

if st.button("Predict Risk"):
    input_data = np.array([[age, chol, bp, cp, hr, angina]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error("High Risk of Heart Disease")
    else:
        st.success("Low Risk of Heart Disease")

    st.info(f"Probability: {round(probability*100, 2)}%")
