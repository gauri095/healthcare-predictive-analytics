import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# Project Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

# --------------------------------------------------
# Check Dataset
# --------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}\n\n"
        "Place diabetes.csv inside the data folder."
    )

if os.path.getsize(DATA_PATH) == 0:
    raise ValueError(
        f"\nDataset is empty:\n{DATA_PATH}\n\n"
        "Download a valid diabetes dataset and replace this file."
    )

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

print(f"Loading dataset from:\n{DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nDataset Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# --------------------------------------------------
# Basic Validation
# --------------------------------------------------

required_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

missing_cols = [
    col for col in required_columns
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"\nMissing columns in dataset:\n{missing_cols}"
    )

# --------------------------------------------------
# Data Cleaning
# --------------------------------------------------

zero_invalid_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for col in zero_invalid_cols:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

# --------------------------------------------------
# Features and Target
# --------------------------------------------------

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# --------------------------------------------------
# Feature Scaling
# --------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Save scaler
scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
joblib.dump(scaler, scaler_path)

# --------------------------------------------------
# Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# Save Processed Data
# --------------------------------------------------

processed_data_path = os.path.join(
    MODELS_DIR,
    "processed_data.pkl"
)

joblib.dump(
    (X_train, X_test, y_train, y_test),
    processed_data_path
)

print("\nPreprocessing completed successfully!")
print(f"Scaler saved to: {scaler_path}")
print(f"Processed data saved to: {processed_data_path}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")