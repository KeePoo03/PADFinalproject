"""Обучение, кросс-валидация, сравнение с простым правилом, 95% ДИ и разбор ошибок."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    BASELINE_ALCOHOL,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.data import clean_wine_data, load_raw_wine
from src.features import build_preprocessor

plt.rcParams["axes.unicode_minus"] = False


class AlcoholRuleBaseline(BaseEstimator, ClassifierMixin):
    """Простое правило для сравнения: считать хорошим вино с крепостью >= порога."""

    def __init__(self, threshold: float = BASELINE_ALCOHOL):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (np.asarray(X["alcohol"], dtype=float) >= self.threshold).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1.0 - p, p])


def bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = RANDOM_STATE) -> tuple[float, float]:
    """95% доверительный интервал для метрики на тестовой выборке (бутстреп)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(metric_fn(y_true[idx], y_score[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def train_and_evaluate() -> dict:
    raw_df = load_raw_wine()
    df, _ = clean_wine_data(raw_df)

    X = df[ALL_FEATURES]
    y = df["target"].values

    # Тестовая выборка (20%) откладывается до самого конца и используется ровно один раз
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    candidates = {
        "Простое правило (alcohol >= 11%)": AlcoholRuleBaseline(threshold=BASELINE_ALCOHOL),
        "LogisticRegression": Pipeline(
            [("prep", build_preprocessor()), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]
        ),
        "RandomForestClassifier": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", RandomForestClassifier(n_estimators=300, max_depth=14, random_state=RANDOM_STATE, n_jobs=-1)),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "average_precision", "f1", "accuracy"]

    cv_rows = []
    for name, est in candidates.items():
        res = cross_validate(est, X_train, y_train, cv=cv, scoring=scoring)
        cv_rows.append(
            {
                "model": name,
                "roc_auc_mean": float(res["test_roc_auc"].mean()),
                "roc_auc_std": float(res["test_roc_auc"].std()),
                "pr_auc_mean": float(res["test_average_precision"].mean()),
                "f1_mean": float(res["test_f1"].mean()),
                "accuracy_mean": float(res["test_accuracy"].mean()),
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("roc_auc_mean", ascending=False)
    print("=== СРАВНЕНИЕ НА 5-КРАТНОЙ КРОСС-ВАЛИДАЦИИ (только train) ===")
    print(cv_df.round(4).to_string(index=False))

    # Выбираем лучшую модель по кросс-валидации
    best_name = cv_df.iloc[0]["model"]
    best_pipe = candidates[best_name]
    best_pipe.fit(X_train, y_train)

    # Единственная итоговая проверка на отложенном тесте
    test_rows = []
    for name, est in candidates.items():
        fitted = best_pipe if name == best_name else est.fit(X_train, y_train)
        proba = fitted.predict_proba(X_test)[:, 1]
        pred = fitted.predict(X_test)
        ci_low, ci_high = bootstrap_ci(y_test, proba, roc_auc_score)
        test_rows.append(
            {
                "model": name,
                "roc_auc": float(roc_auc_score(y_test, proba)),
                "roc_auc_ci95": f"[{ci_low:.3f}; {ci_high:.3f}]",
                "pr_auc": float(average_precision_score(y_test, proba)),
                "f1": float(f1_score(y_test, pred)),
                "accuracy": float(accuracy_score(y_test, pred)),
            }
        )

    test_df = pd.DataFrame(test_rows)
    print("\n=== ИТОГ НА ОТЛОЖЕННОМ ТЕСТЕ (использован 1 раз) ===")
    print(test_df.round(4).to_string(index=False))

    # Важность признаков (permutation importance на тесте)
    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="roc_auc"
    )
    imp_df = pd.DataFrame(
        {"feature": ALL_FEATURES, "importance": perm.importances_mean, "std": perm.importances_std}
    ).sort_values("importance", ascending=False)
    print("\n=== ТОП ВАЖНЫХ ПРИЗНАКОВ (Permutation Importance, ROC-AUC) ===")
    print(imp_df.head(8).round(4).to_string(index=False))

    # Разбор ошибок на тесте
    best_proba = best_pipe.predict_proba(X_test)[:, 1]
    best_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)

    err_df = X_test.copy()
    err_df["quality"] = df.loc[X_test.index, "quality"]
    err_df["y_true"] = y_test
    err_df["y_pred"] = best_pred
    err_df["proba"] = best_proba.round(3)
    err_df["is_error"] = err_df["y_true"] != err_df["y_pred"]

    by_quality = err_df.groupby("quality").agg(n=("is_error", "size"), error_rate=("is_error", "mean"))
    print("\n=== РАЗБОР ОШИБОК ПО ОЦЕНКАМ QUALITY ===")
    print(by_quality.round(3))

    worst_fp = err_df[(err_df["y_true"] == 0) & (err_df["y_pred"] == 1)].sort_values("proba", ascending=False).head(3)
    worst_fn = err_df[(err_df["y_true"] == 1) & (err_df["y_pred"] == 0)].sort_values("proba", ascending=True).head(3)
    print("\nПримеры самых уверенных ложных срабатываний (FP):")
    print(worst_fp[["wine_type", "alcohol", "volatile_acidity", "quality", "proba"]])
    print("\nПримеры самых уверенных пропусков хорошего вина (FN):")
    print(worst_fn[["wine_type", "alcohol", "volatile_acidity", "quality", "proba"]])

    # Сохранение модели и графиков
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODELS_DIR / "model.joblib")

    # График 6: Сравнение моделей и важность признаков
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=test_df, x="roc_auc", y="model", ax=axes[0])
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_title("Сравнение моделей на тесте (ROC-AUC)")
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_width():.3f}", (p.get_width() + 0.01, p.get_y() + p.get_height() / 2), va="center")

    imp_plot = imp_df.sort_values("importance", ascending=True)
    axes[1].barh(imp_plot["feature"], imp_plot["importance"], xerr=imp_plot["std"])
    axes[1].set_title("Важность признаков (Permutation Importance)")
    axes[1].set_xlabel("Падение ROC-AUC при перемешивании")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "06_model_comparison_and_importance.png", dpi=150)
    plt.close(fig)

    # График 7: Матрица ошибок и доля ошибок по оценкам quality
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set_title(f"Матрица ошибок ({best_name})")
    axes[0].set_xlabel("Предсказание")
    axes[0].set_ylabel("Факт")
    axes[0].set_xticklabels(["Обычное (0)", "Хорошее (1)"])
    axes[0].set_yticklabels(["Обычное (0)", "Хорошее (1)"])

    q_plot = by_quality.reset_index()
    sns.barplot(data=q_plot, x="quality", y="error_rate", ax=axes[1])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Доля ошибок модели по исходным оценкам quality")
    axes[1].set_ylabel("Доля ошибок")
    for idx, row in q_plot.iterrows():
        axes[1].text(idx, row["error_rate"] + 0.03, f"{row['error_rate']:.0%}\n(n={int(row['n'])})", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "07_error_analysis.png", dpi=150)
    plt.close(fig)

    summary = {
        "best_model": best_name,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "cv_results": cv_rows,
        "test_results": test_rows,
        "top_features": imp_df.head(5).to_dict(orient="records"),
    }
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    train_and_evaluate()