import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("logistic_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.set_page_config(page_title="Bank Marketing Prediction", page_icon="🏦")

st.title("🏦 Bank Marketing Deposit Prediction")
st.write("Predict whether a customer will subscribe to a term deposit.")

# Input Features
age = st.number_input("Age", min_value=18, max_value=100, value=35)

job = st.selectbox("Job", list(range(12)),
                   format_func=lambda x: f"Encoded Value: {x}")

marital = st.selectbox("Marital Status", list(range(3)),
                       format_func=lambda x: f"Encoded Value: {x}")

education = st.selectbox("Education", list(range(4)),
                         format_func=lambda x: f"Encoded Value: {x}")

default = st.selectbox("Credit in Default", [0, 1])

balance = st.number_input("Balance", value=1000)

housing = st.selectbox("Housing Loan", [0, 1])

loan = st.selectbox("Personal Loan", [0, 1])

contact = st.selectbox("Contact Type", list(range(3)),
                       format_func=lambda x: f"Encoded Value: {x}")

day = st.slider("Day of Month", 1, 31, 15)

month = st.selectbox("Month", list(range(12)),
                     format_func=lambda x: f"Encoded Value: {x}")

duration = st.number_input("Last Contact Duration (seconds)", value=300)

campaign = st.number_input("Campaign Contacts", min_value=1, value=1)

pdays = st.number_input("Days Since Previous Contact", value=-1)

previous = st.number_input("Previous Contacts", min_value=0, value=0)

poutcome = st.selectbox("Previous Campaign Outcome", list(range(4)),
                        format_func=lambda x: f"Encoded Value: {x}")

if st.button("Predict"):

    features = np.array([[
        age,
        job,
        marital,
        education,
        default,
        balance,
        housing,
        loan,
        contact,
        day,
        month,
        duration,
        campaign,
        pdays,
        previous,
        poutcome
    ]])

    features = scaler.transform(features)

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("✅ Customer is likely to subscribe to a Term Deposit.")
    else:
        st.error("❌ Customer is not likely to subscribe to a Term Deposit.")