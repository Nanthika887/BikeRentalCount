import streamlit as st
import numpy as np
import pickle

# Load trained model
with open("model_pickle2", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="Bike Rental Prediction", layout="centered")

st.title("🚲 Bike Rental Count Prediction")
st.write("Enter details below to predict bike rental count.")

# Inputs
instant = st.number_input("Instant ID", min_value=1, value=1)
season = st.selectbox("Season", [1, 2, 3, 4])
yr = st.selectbox("Year", [0, 1], help="0 = 2011, 1 = 2012")
mnth = st.slider("Month", 1, 12, 1)
holiday = st.selectbox("Holiday", [0, 1])
weekday = st.slider("Weekday", 0, 6, 0)
workingday = st.selectbox("Working Day", [0, 1])
weathersit = st.selectbox("Weather Situation", [1, 2, 3, 4])
temp = st.number_input("Temperature", value=0.5)
atemp = st.number_input("Feeling Temperature", value=0.5)
hum = st.number_input("Humidity", value=0.5)
windspeed = st.number_input("Wind Speed", value=0.2)
casual = st.number_input("Casual Users", value=100)
registered = st.number_input("Registered Users", value=500)

# Since your model used get_dummies on dteday, we skip manual date input
# and keep placeholder zeros for encoded date columns
dummy_date_columns = [0] * 730   # adjust if your training created different count

if st.button("Predict"):
    input_data = np.array([[
        instant, season, yr, mnth, holiday,
        weekday, workingday, weathersit, temp,
        atemp, hum, windspeed, casual, registered,
        *dummy_date_columns
    ]])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Bike Rental Count: {prediction:.2f}")