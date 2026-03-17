import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load dataset
df = pd.read_csv("zomato.csv", encoding="latin1")

# -------------------------
# Data Cleaning (same as training)
# -------------------------

df = df.dropna(subset=['rate', 'approx_cost(for two people)'])

df['rate'] = df['rate'].astype(str)

df = df[~df['rate'].str.contains("NEW")]
df = df[~df['rate'].str.contains("-")]
df = df[~df['rate'].str.contains("Opening")]
df = df[~df['rate'].str.contains("Top")]

df['rate'] = df['rate'].str.split('/').str[0]
df['rate'] = pd.to_numeric(df['rate'], errors='coerce')

df = df.dropna(subset=['rate'])

df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0})
df['book_table'] = df['book_table'].map({'Yes': 1, 'No': 0})

df['approx_cost(for two people)'] = df['approx_cost(for two people)'].replace(',', '', regex=True)
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].astype(float)

# Encode categories
df['location_code'] = df['location'].astype('category').cat.codes
df['rest_type_code'] = df['rest_type'].astype('category').cat.codes

# Create mapping dictionaries
location_map = dict(zip(df['location'], df['location_code']))
rest_type_map = dict(zip(df['rest_type'], df['rest_type_code']))

# Dropdown values
location_names = sorted(location_map.keys())
rest_type_names = sorted(rest_type_map.keys(), key=lambda x: str(x))

# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title="Restaurant Rating Predictor", layout="centered")

st.title("🍽️ Restaurant Rating Predictor")
st.write("Enter restaurant details below to predict its average rating")

online_order = st.selectbox("Online Order Available?", ["Yes", "No"])
book_table = st.selectbox("Book Table Facility?", ["Yes", "No"])
location = st.selectbox("Select Location", location_names)
rest_type = st.selectbox("Select Restaurant Type", rest_type_names)

cost = st.number_input(
    "Approx Cost (for two people)",
    min_value=100,
    max_value=10000,
    step=50
)

# Convert inputs
online_order = 1 if online_order == "Yes" else 0
book_table = 1 if book_table == "Yes" else 0

location_code = location_map[location]
rest_type_code = rest_type_map[rest_type]

# Prediction
if st.button("Predict Rating"):

    features = np.array([[online_order, book_table, location_code, rest_type_code, cost]])

    prediction = model.predict(features)[0]

    st.success(f"⭐ Predicted Rating: {prediction:.2f} / 5.0")

st.markdown("---")
st.write("Built with ❤️ using Python, Machine Learning & Streamlit")