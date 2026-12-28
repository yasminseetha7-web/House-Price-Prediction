import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model
model = joblib.load(
    BASE_DIR / "models" / "house_price_model.pkl"
)

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.write("Predict California house prices using Machine Learning.")

st.sidebar.header("Property Details")

longitude = st.sidebar.number_input(
    "Longitude", value=-122.23
)

latitude = st.sidebar.number_input(
    "Latitude", value=37.88
)

housing_median_age = st.sidebar.number_input(
    "Housing Median Age", value=25.0
)

total_rooms = st.sidebar.number_input(
    "Total Rooms", value=2000.0
)

total_bedrooms = st.sidebar.number_input(
    "Total Bedrooms", value=400.0
)

population = st.sidebar.number_input(
    "Population", value=1000.0
)

households = st.sidebar.number_input(
    "Households", value=350.0
)

median_income = st.sidebar.number_input(
    "Median Income", value=3.5
)

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted House Price: ${prediction:,.2f}"
    )

st.markdown("---")
st.caption("Machine Learning Project | Linear Regression")