"""Загрузка, проверка качества, очистка и валидация данных Wine Quality."""
from pathlib import Path

import pandas as pd

from src.config import (
    ALL_FEATURES,
    NUM_FEATURES,
    QUALITY_THRESHOLD,
    RAW_DIR,
    RED_WINE_FILE,
    WHITE_WINE_FILE,
)


def _read_wine_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=",")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def load_raw_wine(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    red = _read_wine_csv(raw_dir / RED_WINE_FILE.name)
    red["wine_type"] = "red"

    white = _read_wine_csv(raw_dir / WHITE_WINE_FILE.name)
    white["wine_type"] = "white"

    raw = pd.concat([red, white], ignore_index=True)
    return raw


def count_iqr_outliers(df: pd.DataFrame, cols: list[str]) -> dict[str, int]:
    """Считает количество выбросов по правилу 1.5 * IQR для каждого числового столбца."""
    outlier_counts = {}
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((df[col] < low) | (df[col] > high)).sum())
    return outlier_counts


def clean_wine_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Проверяет типы, пропуски, дубликаты, выбросы и выполняет очистку."""
    df = raw.copy()

    # 1. Пропуски
    missing_total = int(df.isna().sum().sum())

    # 2. Полные дубликаты
    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. Выбросы (фиксируем число до анализа, не удаляем — реальные свойства сладких/крепких вин)
    outliers_by_col = count_iqr_outliers(df, NUM_FEATURES)
    rows_with_any_outlier = pd.Series(False, index=df.index)
    for col in NUM_FEATURES:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        rows_with_any_outlier |= (df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)

    # 4. Целевая переменная: 1 — качественное вино (quality >= 6), 0 — обычное
    df["target"] = (df["quality"] >= QUALITY_THRESHOLD).astype(int)

    # 5. Автоматические проверки (останавливают расчёт при нарушении)
    validate_clean_data(df)

    report = {
        "raw_rows": len(raw),
        "raw_cols": raw.shape[1],
        "missing_total": missing_total,
        "duplicates_removed": dup_count,
        "clean_rows": len(df),
        "clean_cols": df.shape[1],
        "rows_with_iqr_outliers": int(rows_with_any_outlier.sum()),
        "outliers_by_col": outliers_by_col,
        "target_share": float(df["target"].mean()),
    }
    return df, report


def validate_clean_data(df: pd.DataFrame) -> None:
    """Автоматические проверки корректности данных перед анализом и обучением."""
    required = set(ALL_FEATURES + ["quality", "target"])
    missing_cols = required - set(df.columns)
    assert not missing_cols, f"Отсутствуют столбцы: {missing_cols}"
    assert len(df) >= 5000, f"Слишком мало строк после очистки: {len(df)} < 5000"
    assert df.isna().sum().sum() == 0, "После очистки остались пропуски!"
    assert df.duplicated().sum() == 0, "После очистки остались дубликаты!"
    assert set(df["wine_type"].unique()) == {"red", "white"}, "Неожиданные значения wine_type"
    assert (df["ph"] > 0).all() and (df["ph"] <= 14).all(), "Некорректные значения pH"
    assert (df["alcohol"] > 0).all(), "Некорректные значения крепости alcohol"
    assert set(df["target"].unique()) <= {0, 1}, "target должен быть бинарным (0 или 1)"


if __name__ == "__main__":
    raw_df = load_raw_wine()
    clean_df, info = clean_wine_data(raw_df)
    print("Отчёт по данным:")
    for k, v in info.items():
        print(f"  {k}: {v}")