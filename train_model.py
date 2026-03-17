import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("📂 Loading dataset...")

df = pd.read_csv(
    "zomato.csv",
    encoding="latin1",
    engine="python",
    on_bad_lines="skip",
    nrows=5000
)

print("✅ Dataset loaded successfully!")

# -------------------------
# Data Cleaning
# -------------------------

# Remove rows with missing values
df = df.dropna(subset=['rate', 'approx_cost(for two people)'])

# Clean rating column
df['rate'] = df['rate'].astype(str)

# Remove unwanted text rows
df = df[~df['rate'].str.contains("NEW")]
df = df[~df['rate'].str.contains("-")]
df = df[~df['rate'].str.contains("Opening")]
df = df[~df['rate'].str.contains("Top")]

# Extract numeric rating
df['rate'] = df['rate'].str.split('/').str[0]

# Convert to float safely
df['rate'] = pd.to_numeric(df['rate'], errors='coerce')

# Drop invalid rows
df = df.dropna(subset=['rate'])

# Convert Yes/No to numbers
df['online_order'] = df['online_order'].map({'Yes': 1, 'No': 0})
df['book_table'] = df['book_table'].map({'Yes': 1, 'No': 0})

# Clean cost column
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].replace(',', '', regex=True)
df['approx_cost(for two people)'] = df['approx_cost(for two people)'].astype(float)

# Encode categorical columns
df['location'] = df['location'].astype('category').cat.codes
df['rest_type'] = df['rest_type'].astype('category').cat.codes

# -------------------------
# Features & Target
# -------------------------

X = df[['online_order', 'book_table', 'location', 'rest_type', 'approx_cost(for two people)']]
y = df['rate']

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("🤖 Training Random Forest model...")

# -------------------------
# Train Model
# -------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("✅ Model training completed!")

# -------------------------
# Evaluation
# -------------------------

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Evaluation")
print("----------------------")
print("Mean Absolute Error:", round(mae,3))
print("R² Score:", round(r2,3))

# -------------------------
# Save Model
# -------------------------

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n💾 Model saved successfully as model.pkl")
print("🎉 Training completed!")