"""Загрузка обученной модели и прогноз качества отдельной партии вина."""
from pathlib import Path

import joblib
import pandas as pd

from src.config import ALL_FEATURES, BASELINE_ALCOHOL, MODELS_DIR
from src.train import train_and_evaluate

DEFAULT_MODEL_PATH = MODELS_DIR / "model.joblib"


def get_or_train_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Загружает модель с диска или обучает её, если файл ещё не создан."""
    if not model_path.exists():
        train_and_evaluate()
    return joblib.load(model_path)


def predict_wine(features: dict, model=None, threshold: float = 0.5) -> dict:
    """Возвращает вероятность хорошего качества, решение модели и решение простого правила."""
    if model is None:
        model = get_or_train_model()
    row = pd.DataFrame([features], columns=ALL_FEATURES)
    proba = float(model.predict_proba(row)[0, 1])
    return {
        "proba": proba,
        "model_decision": proba >= threshold,
        "rule_decision": float(features["alcohol"]) >= BASELINE_ALCOHOL,
    }