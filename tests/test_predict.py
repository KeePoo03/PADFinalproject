import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import ALL_FEATURES, RANDOM_STATE
from src.features import build_preprocessor
from src.predict import predict_wine

SAMPLE = {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.30,
    "citric_acid": 0.35,
    "residual_sugar": 2.5,
    "chlorides": 0.06,
    "free_sulfur_dioxide": 20.0,
    "total_sulfur_dioxide": 60.0,
    "density": 0.996,
    "ph": 3.25,
    "sulphates": 0.65,
    "alcohol": 11.5,
    "wine_type": "white",
}


def test_predict_wine_returns_expected_keys(tmp_path):
    X = pd.DataFrame([SAMPLE, {**SAMPLE, "alcohol": 8.8}], columns=ALL_FEATURES)
    y = [1, 0]
    pipe = Pipeline(
        [("prep", build_preprocessor()), ("clf", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE))]
    ).fit(X, y)

    model_file = tmp_path / "model.joblib"
    joblib.dump(pipe, model_file)
    loaded = joblib.load(model_file)

    res = predict_wine(SAMPLE, model=loaded, threshold=0.5)
    assert 0.0 <= res["proba"] <= 1.0
    assert isinstance(res["model_decision"], bool)
    assert res["rule_decision"] is True