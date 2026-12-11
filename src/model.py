import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

from src.data_engine import FEATURES

def build_models():
    return {
        "Neural Network": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                alpha=0.01,
                learning_rate_init=0.003,
                max_iter=1200,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=40,
                random_state=42
            )
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1500, class_weight="balanced")
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42
        )
    }

def train_and_evaluate(df):
    X = df[FEATURES]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    models = build_models()
    results = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probability)
        })
        fitted[name] = model

    table = pd.DataFrame(results).sort_values(
        ["Recall", "ROC-AUC"], ascending=False
    ).reset_index(drop=True)

    selected_name = table.iloc[0]["Model"]
    selected_model = fitted[selected_name]
    predictions = selected_model.predict(X_test)
    probabilities = selected_model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        selected_model, X, y, cv=cv,
        scoring=["accuracy", "recall", "f1", "roc_auc"]
    )

    importance = permutation_importance(
        selected_model, X_test, y_test,
        n_repeats=15, random_state=42, scoring="roc_auc"
    )

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": importance.importances_mean
    }).sort_values("Importance", ascending=False)

    return {
        "models": fitted,
        "selected_name": selected_name,
        "selected_model": selected_model,
        "metrics": table,
        "confusion": confusion_matrix(y_test, predictions),
        "importance": importance_df,
        "cv": {k: float(np.mean(v)) for k, v in cv_results.items()
               if k.startswith("test_")},
        "test_accuracy": accuracy_score(y_test, predictions),
        "test_recall": recall_score(y_test, predictions),
        "test_f1": f1_score(y_test, predictions),
        "test_auc": roc_auc_score(y_test, probabilities),
        "test_size": len(y_test)
    }
