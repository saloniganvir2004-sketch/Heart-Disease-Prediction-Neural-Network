import pandas as pd
from src.data_engine import FEATURES
from src.model import build_models

def test_feature_count():
    assert len(FEATURES) == 13

def test_model_registry():
    models = build_models()
    assert "Neural Network" in models
    assert "Logistic Regression" in models
    assert "Random Forest" in models

def test_dataset_schema():
    from src.data_engine import load_data
    df = load_data()
    assert df.shape == (270, 14)
    assert list(df.columns) == FEATURES + ["target"]
    assert set(df["target"].unique()) == {0, 1}
