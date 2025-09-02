import streamlit as st
import numpy as np
import pandas as pd
import pickle as pkl
from xgboost import XGBClassifier

# Load model and pipeline
with open('churn_model.pkl', 'rb') as f:
    model = pkl.load(f)

with open('pipe.pkl', 'rb') as f:
    pipe = pkl.load(f)

st.title("Bank Customer Churn Prediction")

st.write("Enter customer details to predict churn:")

# Input fields
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
age = st.number_input("Age", min_value=18, max_value=100, value=40)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=20, value=5)
balance = st.number_input("Balance", min_value=0.0, value=50000.0)
num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)
has_cr_card = st.selectbox("Has Credit Card", ["No", "Yes"], index=1)
is_active_member = st.selectbox("Is Active Member", ["No", "Yes"], index=1)
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)
geography = st.selectbox("Geography", ["France", "Germany", "Spain"], index=0)
gender = st.selectbox("Gender", ["Female", "Male"], index=0)

# Prepare input for model
if st.button("Predict Churn"):
    input_dict = {
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_cr_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active_member == "Yes" else 0,
        "EstimatedSalary": estimated_salary,
        "Geography_Germany": geography == "Germany",
        "Geography_Spain": geography == "Spain",
        "Gender_Male": gender == "Male"
    }
    input_df = pd.DataFrame([input_dict])

    # Transform input
    input_transformed = pipe.transform(input_df)

    # Predict
    pred = model.predict(input_transformed)[0]
    pred_proba = model.predict_proba(input_transformed)[0][1]

    if pred == 1:
        st.success(f"Prediction: Customer is likely to churn. Probability: {pred_proba:.2f}")
    else:
        st.error(f"Prediction: Customer is not likely to churn. Probability: {pred_proba:.2f}")