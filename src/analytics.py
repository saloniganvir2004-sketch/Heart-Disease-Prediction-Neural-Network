import pandas as pd

FEATURE_LABELS = {
    "age": "Age",
    "sex": "Sex",
    "chest_pain": "Chest pain type",
    "resting_bp": "Resting blood pressure",
    "cholesterol": "Serum cholesterol",
    "fasting_blood_sugar": "Fasting blood sugar",
    "resting_ecg": "Resting ECG",
    "max_heart_rate": "Maximum heart rate",
    "exercise_angina": "Exercise-induced angina",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "major_vessels": "Major vessels",
    "thal": "Thalassemia"
}

def explain_input(values, importance):
    rows = []
    for feature, value in values.items():
        score = importance.loc[
            importance["Feature"] == feature, "Importance"
        ]
        rows.append({
            "Clinical variable": FEATURE_LABELS.get(feature, feature),
            "Entered value": value,
            "Model importance": float(score.iloc[0]) if len(score) else 0
        })
    return pd.DataFrame(rows).sort_values(
        "Model importance", ascending=False
    )
