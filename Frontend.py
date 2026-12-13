import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")

st.title("Insurance Premium Category Predictor")
st.markdown("Enter your details below:")

# Input fields
age = st.number_input("Age", min_value=1, max_value=119, value=30)
weight = st.number_input("Weight (kg)", min_value=1.0, value=65.0)
height = st.number_input("Height (m)", min_value=0.5, max_value=2.5, value=1.7)
income_lpa = st.number_input("Annual Income (LPA)", min_value=0.1, max_value=119.0, value=10.0)
smoker = st.radio("Are you a smoker?", options=[False, True], format_func=lambda s: "Yes" if s else "No", horizontal=True)
city = st.text_input("City", value="Mumbai")
occupation = st.selectbox(
    "Occupation",
    ['retired', 'freelancer', 'student', 'government_job', 'business_owner', 'unemployed', 'private_job'],
    format_func=lambda o: o.replace("_", " ").title(),
)

if st.button("Predict Premium Category"):
    input_data = {
        "age": age,
        "weight": weight,
        "height": height,
        "income_lpa": income_lpa,
        "smoker": smoker,
        "city": city,
        "occupation": occupation
    }

    try:
        # The free server sleeps when idle, so the first request can take about a minute
        with st.spinner("Predicting... the first request can take about a minute"):
            response = requests.post(API_URL, json=input_data, timeout=90)
        result = response.json()

        if response.status_code == 200 and "response" in result:
            prediction = result["response"]
            st.success(f"Predicted Insurance Premium Category: **{prediction['predicted_category']}**")
            st.metric("Confidence", f"{prediction['confidence']:.0%}")
            st.write("Class probabilities")
            for name, prob in prediction["class_probabilities"].items():
                st.progress(prob, text=f"{name}: {prob:.0%}")
            st.caption("Learning project trained on 100 rows. Not a real premium quote.")
        else:
            st.error(f"API Error: {response.status_code}")
            st.write(result)

    except requests.exceptions.Timeout:
        st.error("The server took too long to respond. Please try again.")
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the API server. Make sure it is running.")
    except ValueError:
        st.error("The server sent an unreadable response. It may still be starting, so try again.")
