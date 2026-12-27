"""Конфигурация проекта: пути, константы, список признаков."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"

RED_WINE_FILE = RAW_DIR / "winequality-red.csv"
WHITE_WINE_FILE = RAW_DIR / "winequality-white.csv"

RANDOM_STATE = 42
ALPHA = 0.05
QUALITY_THRESHOLD = 6
BASELINE_ALCOHOL = 11.0

NUM_FEATURES = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "ph",
    "sulphates",
    "alcohol",
]
CAT_FEATURES = ["wine_type"]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES