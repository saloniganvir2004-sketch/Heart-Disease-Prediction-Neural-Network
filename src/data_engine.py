import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/heart/heart.dat"

FEATURES = [
    "age", "sex", "chest_pain", "resting_bp", "cholesterol",
    "fasting_blood_sugar", "resting_ecg", "max_heart_rate",
    "exercise_angina", "oldpeak", "slope", "major_vessels", "thal"
]

def load_data():
    df = pd.read_csv(DATA_URL, sep=r"\s+", header=None)
    df.columns = FEATURES + ["target"]
    df["target"] = (df["target"] == 2).astype(int)
    if df.shape != (270, 14) or df.isna().any().any():
        raise ValueError("Dataset validation failed.")
    return df
