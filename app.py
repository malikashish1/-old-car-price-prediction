
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Old Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Application title
st.title("🚗 Old Car Price Prediction")
st.write("Enter your car details to predict its resale price.")

# Car details input
car_name = st.selectbox(
    "Select Car Name",
    ["Swift", "Venue", "Verna", "Baleno", "i20", "WagonR"]
)

year = st.number_input(
    "Manufacturing Year",
    min_value=2000,
    max_value=2026,
    value=2019
)

km_driven = st.number_input(
    "Kilometers Driven",
    min_value=0,
    max_value=500000,
    value=40000
)

condition = st.selectbox(
    "Select Car Condition",
    ["Good", "Excellent", "Average"]
)

# Prediction button
if st.button("Predict Car Price"):

    car_data = {
        "Car_Name": car_name,
        "Year": year,
        "KM_Driven": km_driven,
        "Condition": condition
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=car_data
        )

        if response.status_code == 200:
            result = response.json()

            price = result["Predicted_Price"]

            st.success("Prediction Successful!")

            st.subheader(
                f"Estimated Price: ₹{price} Lakhs"
            )

        else:
            st.error("Prediction failed. Please check FastAPI.")

    except requests.exceptions.ConnectionError:
        st.error("FastAPI server is not running!")
