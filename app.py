"""Интерактивный дашборд Streamlit для отбора партий вина перед дегустацией."""
import json

import pandas as pd
import streamlit as st

from src.analysis import build_segments_summary, save_eda_charts, test_hypotheses
from src.config import BASELINE_ALCOHOL, REPORTS_DIR
from src.data import clean_wine_data, load_raw_wine
from src.predict import get_or_train_model, predict_wine
from src.train import train_and_evaluate

st.set_page_config(page_title="Отбор партий вина — ML-дашборд", layout="wide")


@st.cache_resource
def load_cached_model():
    return get_or_train_model()


@st.cache_data
def load_cached_data_and_metrics():
    df, report = clean_wine_data(load_raw_wine())
    metrics_file = REPORTS_DIR / "metrics.json"
    if not metrics_file.exists():
        train_and_evaluate()
    with open(metrics_file, encoding="utf-8") as f:
        metrics = json.load(f)
    if not (REPORTS_DIR / "01_target_distribution.png").exists():
        save_eda_charts(df)
    hyp = test_hypotheses(df)
    segs = build_segments_summary(df)
    return df, report, metrics, hyp, segs


model = load_cached_model()
df, data_report, metrics, hyp_df, segs = load_cached_data_and_metrics()

st.title("Предварительный отбор партий вина перед дегустацией")
st.caption("Данные: UCI Wine Quality (Red + White) | Модель: Pipeline + RandomForestClassifier")

# Боковая панель управления
st.sidebar.header("Параметры партии вина")
wine_type = st.sidebar.selectbox("Тип вина", ["white", "red"])
alcohol = st.sidebar.slider("Крепость (alcohol, %)", 8.0, 15.0, 11.2, 0.1)
volatile_acidity = st.sidebar.slider("Летучая кислотность (volatile_acidity)", 0.08, 1.60, 0.30, 0.02)
sulphates = st.sidebar.slider("Сульфаты (sulphates)", 0.20, 2.00, 0.65, 0.02)
residual_sugar = st.sidebar.slider("Остаточный сахар (residual_sugar)", 0.5, 25.0, 2.5, 0.5)
threshold = st.sidebar.slider("Порог вероятности для отбора", 0.30, 0.80, 0.50, 0.05)

with st.sidebar.expander("Дополнительные физико-химические параметры"):
    fixed_acidity = st.number_input("fixed_acidity", 3.0, 16.0, 7.0, 0.1)
    citric_acid = st.number_input("citric_acid", 0.0, 1.7, 0.32, 0.02)
    chlorides = st.number_input("chlorides", 0.005, 0.65, 0.05, 0.005, format="%.3f")
    free_so2 = st.number_input("free_sulfur_dioxide", 1.0, 300.0, 29.0, 1.0)
    total_so2 = st.number_input("total_sulfur_dioxide", 6.0, 450.0, 115.0, 5.0)
    density = st.number_input("density", 0.985, 1.040, 0.994, 0.001, format="%.4f")
    ph = st.number_input("ph", 2.7, 4.1, 3.21, 0.02)

features_input = {
    "fixed_acidity": fixed_acidity,
    "volatile_acidity": volatile_acidity,
    "citric_acid": citric_acid,
    "residual_sugar": residual_sugar,
    "chlorides": chlorides,
    "free_sulfur_dioxide": free_so2,
    "total_sulfur_dioxide": total_so2,
    "density": density,
    "ph": ph,
    "sulphates": sulphates,
    "alcohol": alcohol,
    "wine_type": wine_type,
}

tab1, tab2, tab3 = st.tabs(["Прогноз для партии", "Модели и важность признаков", "Анализ сегментов и гипотез"])

with tab1:
    res = predict_wine(features_input, model=model, threshold=threshold)
    c1, c2, c3 = st.columns(3)
    c1.metric("Вероятность quality >= 6", f"{res['proba']:.1%}")
    c2.metric("Решение ML-модели", "Отбирать" if res["model_decision"] else "На доработку")
    c3.metric(f"Простое правило (alcohol >= {BASELINE_ALCOHOL}%)", "Отбирать" if res["rule_decision"] else "Не отбирать")

    if res["model_decision"]:
        st.success(
            f"Партия рекомендуется к допуску на дегустацию премиальной линейки "
            f"(вероятность {res['proba']:.1%} >= порога {threshold:.0%})."
        )
    else:
        st.warning(
            f"Партия не проходит порог ({res['proba']:.1%} < {threshold:.0%}). "
            f"Рекомендуется дополнительная проверка технологом перед отправкой."
        )

    st.subheader("Сравнение с типичными показателями хороших вин")
    good_means = df[df["target"] == 1][["alcohol", "volatile_acidity", "sulphates", "residual_sugar"]].mean().round(3)
    comp = pd.DataFrame(
        {
            "Текущая партия": [alcohol, volatile_acidity, sulphates, residual_sugar],
            "Среднее у хороших вин (quality >= 6)": good_means.values,
        },
        index=["alcohol", "volatile_acidity", "sulphates", "residual_sugar"],
    )
    st.dataframe(comp, use_container_width=True)

with tab2:
    st.subheader("Сравнение моделей на отложенном тесте")
    st.dataframe(pd.DataFrame(metrics["test_results"]), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(str(REPORTS_DIR / "06_model_comparison_and_importance.png"))
    with col_b:
        st.image(str(REPORTS_DIR / "07_error_analysis.png"))

with tab3:
    st.subheader("Проверка статистических гипотез (поправка Холма)")
    st.dataframe(hyp_df, use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.image(str(REPORTS_DIR / "03_alcohol_segments.png"))
    with col_d:
        st.image(str(REPORTS_DIR / "04_simpson_check.png"))