import streamlit as st
import pandas as pd
import joblib

# Load files
model = joblib.load("LR_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

le_model = joblib.load("le_model.pkl")
le_transmission = joblib.load("le_transmission.pkl")
le_fuel = joblib.load("le_fuel.pkl")

st.title("Ford Car Price Prediction")

model_name = st.selectbox("Model", list(le_model.classes_))
year = st.number_input("Year", min_value=1990, max_value=2025, value=2018)
transmission = st.selectbox("Transmission", list(le_transmission.classes_))
mileage = st.number_input("Mileage", min_value=0, value=30000)
fuelType = st.selectbox("Fuel Type", list(le_fuel.classes_))
tax = st.number_input("Tax", min_value=0, value=145)
mpg = st.number_input("MPG", min_value=0.0, value=55.4)
engineSize = st.number_input("Engine Size", min_value=0.5, value=1.5)

if st.button("Predict Price"):

    model_encoded = le_model.transform([model_name])[0]
    transmission_encoded = le_transmission.transform([transmission])[0]
    fuel_encoded = le_fuel.transform([fuelType])[0]

    input_data = pd.DataFrame(
        [[model_encoded, year, transmission_encoded, mileage,
          fuel_encoded, tax, mpg, engineSize]],
        columns=columns
    )

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    st.success(f"Predicted Price: £{prediction[0]:,.2f}")