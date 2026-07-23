import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("train.csv")

# Create Label Encoders
le_model = LabelEncoder()
le_transmission = LabelEncoder()
le_fuel = LabelEncoder()

# Encode categorical columns
df["model"] = le_model.fit_transform(df["model"])
df["transmission"] = le_transmission.fit_transform(df["transmission"])
df["fuelType"] = le_fuel.fit_transform(df["fuelType"])

# Features and target
X = df.drop("price", axis=1)
y = df["price"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Save files
joblib.dump(model, "LR_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "columns.pkl")
joblib.dump(le_model, "le_model.pkl")
joblib.dump(le_transmission, "le_transmission.pkl")
joblib.dump(le_fuel, "le_fuel.pkl")

print("Model Trained Successfully!")
print("Files Saved Successfully!")