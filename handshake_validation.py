import pandas as pd
import numpy as np

# -----------------------------
# Task 2: Patient Input Validation (Production-Ready)
# -----------------------------

# Define the required columns for both datasets
REQUIRED_FEATURES = [
    # EarlyMed
    'Chest_Pain', 'Shortness_of_Breath', 'Fatigue', 'Palpitations',
    'Dizziness', 'Swelling', 'Pain_Arms_Jaw_Back', 'Cold_Sweats_Nausea',
    'High_BP', 'High_Cholesterol', 'Diabetes', 'Smoking', 'Obesity',
    'Sedentary_Lifestyle', 'Family_History', 'Chronic_Stress',
    'Gender', 'Age',
    # Cardio Train
    'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc',
    'smoke', 'alco', 'active'
]

# -----------------------------
# Input Structure Verification
# -----------------------------
def verify_input_structure(df: pd.DataFrame) -> pd.DataFrame:
    """Check for missing/extra columns and ensure numeric types."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame!")

    missing_cols = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns detected: {missing_cols}")

    extra_cols = [col for col in df.columns if col not in REQUIRED_FEATURES]
    if extra_cols:
        raise ValueError(f"Unexpected columns found: {extra_cols}")

    clean_df = df[REQUIRED_FEATURES].copy()

    if clean_df.isnull().any().any():
        raise ValueError("Input contains missing values!")

    # Convert non-numeric columns to numeric
    for col in REQUIRED_FEATURES:
        if not np.issubdtype(clean_df[col].dtype, np.number):
            clean_df[col] = pd.to_numeric(clean_df[col], errors="raise")

    return clean_df

# -----------------------------
# Validate Patient Ranges
# -----------------------------
def check_patient_ranges(df: pd.DataFrame) -> None:
    """Ensure all numeric features are within medically plausible limits."""
    if (df["Age"] < 0).any() or (df["Age"] > 120).any():
        raise ValueError("Age must be between 0 and 120 years.")
    if (df["height"] < 120).any() or (df["height"] > 220).any():
        raise ValueError("Height must be between 120 and 220 cm.")
    if (df["weight"] < 30).any() or (df["weight"] > 200).any():
        raise ValueError("Weight must be between 30 and 200 kg.")
    if (df["ap_hi"] < 70).any() or (df["ap_hi"] > 250).any():
        raise ValueError("Systolic BP must be 70–250 mmHg.")
    if (df["ap_lo"] < 40).any() or (df["ap_lo"] > 160).any():
        raise ValueError("Diastolic BP must be 40–160 mmHg.")
    if (df["ap_lo"] > df["ap_hi"]).any():
        raise ValueError("Diastolic BP cannot exceed systolic BP.")
    if not df["cholesterol"].isin([1,2,3]).all():
        raise ValueError("Cholesterol levels must be 1, 2, or 3.")
    if not df["gluc"].isin([1,2,3]).all():
        raise ValueError("Glucose levels must be 1, 2, or 3.")

    # Check binary columns
    binary_features = [
        'Chest_Pain', 'Shortness_of_Breath', 'Fatigue', 'Palpitations',
        'Dizziness', 'Swelling', 'Pain_Arms_Jaw_Back', 'Cold_Sweats_Nausea',
        'High_BP', 'High_Cholesterol', 'Diabetes', 'Smoking', 'Obesity',
        'Sedentary_Lifestyle', 'Family_History', 'Chronic_Stress',
        'Gender', 'smoke', 'alco', 'active'
    ]
    for col in binary_features:
        if not df[col].isin([0,1]).all():
            raise ValueError(f"Feature '{col}' must be 0 or 1.")

# -----------------------------
# Combined Validation Function
# -----------------------------
def validate_patient_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Runs structure and range checks.
    Returns cleaned and validated input ready for prediction.
    """
    verified = verify_input_structure(df)
    check_patient_ranges(verified)
    return verified

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    sample_input = pd.DataFrame([{
        'Chest_Pain': 1, 'Shortness_of_Breath': 0, 'Fatigue': 0, 'Palpitations': 0,
        'Dizziness': 0, 'Swelling': 0, 'Pain_Arms_Jaw_Back': 0, 'Cold_Sweats_Nausea': 0,
        'High_BP': 1, 'High_Cholesterol': 1, 'Diabetes': 0, 'Smoking': 0, 'Obesity': 0,
        'Sedentary_Lifestyle': 1, 'Family_History': 1, 'Chronic_Stress': 1,
        'Gender': 1, 'Age': 55, 'height': 170, 'weight': 70, 'ap_hi': 140, 'ap_lo': 90,
        'cholesterol': 2, 'gluc': 1, 'smoke': 0, 'alco': 0, 'active': 1
    }])

    cleaned = validate_patient_input(sample_input)
    print("Input validation successful. Cleaned data:")
    print(cleaned)
