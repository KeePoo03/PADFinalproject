"""Разведочный анализ, сегменты, проверка парадокса Симпсона и гипотезы."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from src.config import ALPHA, BASELINE_ALCOHOL, NUM_FEATURES, REPORTS_DIR
from src.data import clean_wine_data, load_raw_wine

plt.rcParams["axes.unicode_minus"] = False


def build_segments_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Считает доли качественных вин, средние и размеры групп (n) по сегментам."""
    work = df.copy()
    work["alcohol_seg"] = pd.cut(
        work["alcohol"],
        bins=[0, 9.5, BASELINE_ALCOHOL, 20],
        labels=["низкая (<9.5%)", "средняя (9.5-11%)", "высокая (>=11%)"],
        right=False,
    )
    work["sugar_seg"] = np.where(
        work["residual_sugar"] > work["residual_sugar"].median(),
        "сладкое (> медианы)",
        "сухое (<= медианы)",
    )
    work["va_seg"] = np.where(
        work["volatile_acidity"] > work["volatile_acidity"].median(),
        "высокая лет. кислотность",
        "низкая лет. кислотность",
    )

    seg_wine = work.groupby("wine_type").agg(
        n=("target", "size"),
        good_share=("target", "mean"),
        mean_quality=("quality", "mean"),
        mean_alcohol=("alcohol", "mean"),
    )
    seg_alc = work.groupby("alcohol_seg", observed=False).agg(
        n=("target", "size"),
        good_share=("target", "mean"),
        mean_quality=("quality", "mean"),
    )

    # 3 среза + проверка парадокса Симпсона: сохраняется ли влияние сахара и кислоты внутри сегментов
    slice_sugar_all = work.groupby("sugar_seg").agg(n=("target", "size"), good_share=("target", "mean"))
    slice_sugar_by_type = work.groupby(["wine_type", "sugar_seg"]).agg(
        n=("target", "size"), good_share=("target", "mean")
    )
    slice_va_by_type = work.groupby(["wine_type", "va_seg"]).agg(
        n=("target", "size"), good_share=("target", "mean")
    )
    slice_alc_by_type = work.groupby(["wine_type", "alcohol_seg"], observed=False).agg(
        n=("target", "size"), good_share=("target", "mean")
    )

    return {
        "seg_wine": seg_wine,
        "seg_alc": seg_alc,
        "slice_sugar_all": slice_sugar_all,
        "slice_sugar_by_type": slice_sugar_by_type,
        "slice_va_by_type": slice_va_by_type,
        "slice_alc_by_type": slice_alc_by_type,
    }


def test_hypotheses(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет 3 гипотезы: z-тест для долей + 95% ДИ + поправка Холма."""
    va_med = df["volatile_acidity"].median()

    specs = [
        (
            "H1: Доля хороших вин выше при высокой крепости (>=11% против <11%)",
            df["alcohol"] >= BASELINE_ALCOHOL,
            "Крепкое (>=11%)",
            "Менее крепкое (<11%)",
        ),
        (
            "H2: Доля хороших вин различается между белым и красным вином",
            df["wine_type"] == "white",
            "Белое (white)",
            "Красное (red)",
        ),
        (
            "H3: Доля хороших вин выше при низкой летучей кислотности (<= медианы)",
            df["volatile_acidity"] <= va_med,
            "Низкая VA",
            "Высокая VA",
        ),
    ]

    rows = []
    raw_pvals = []
    for name, mask1, g1_name, g2_name in specs:
        g1 = df.loc[mask1, "target"]
        g2 = df.loc[~mask1, "target"]
        c1, n1 = int(g1.sum()), int(len(g1))
        c2, n2 = int(g2.sum()), int(len(g2))
        p1, p2 = c1 / n1, c2 / n2

        # Проверка применимости z-теста: в каждой группе >= 5 успехов и неудач
        assert min(c1, n1 - c1, c2, n2 - c2) >= 5, "Нарушено условие нормальной аппроксимации для z-теста"

        _, pval = proportions_ztest([c1, c2], [n1, n2])
        ci_low, ci_high = confint_proportions_2indep(c1, n1, c2, n2, method="newcomb")

        raw_pvals.append(float(pval))
        rows.append(
            {
                "hypothesis": name,
                "group_1": f"{g1_name} (n={n1})",
                "share_1": round(p1, 4),
                "group_2": f"{g2_name} (n={n2})",
                "share_2": round(p2, 4),
                "diff_pp": round((p1 - p2) * 100, 2),
                "ci_95_pp": f"[{ci_low * 100:.2f}; {ci_high * 100:.2f}]",
                "p_raw": float(pval),
            }
        )

    reject, p_holm, _, _ = multipletests(raw_pvals, alpha=ALPHA, method="holm")
    res = pd.DataFrame(rows)
    res["p_holm"] = p_holm
    res["reject_H0"] = reject
    return res


def save_eda_charts(df: pd.DataFrame, reports_dir: Path = REPORTS_DIR) -> list[Path]:
    """Строит и сохраняет 5 графиков в папку reports/."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. Распределение оценок и целевой переменной по типу вина
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.countplot(data=df, x="quality", hue="wine_type", ax=axes[0])
    axes[0].set_title("Распределение оценок quality по типу вина")
    axes[0].set_xlabel("Оценка quality")
    axes[0].set_ylabel("Количество партий")

    shares = df.groupby("wine_type")["target"].mean().reset_index()
    sns.barplot(data=shares, x="wine_type", y="target", ax=axes[1])
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Доля хороших вин (quality >= 6)")
    axes[1].set_ylabel("Доля хороших вин")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02), ha="center")
    plt.tight_layout()
    p1 = reports_dir / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Крепость (alcohol) и летучая кислотность для двух классов
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.boxplot(data=df, x="target", y="alcohol", ax=axes[0])
    axes[0].set_title("Крепость (alcohol) для обычных (0) и хороших (1) вин")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["Обычное (0)", "Хорошее (1)"])

    sns.boxplot(data=df, x="target", y="volatile_acidity", ax=axes[1])
    axes[1].set_title("Летучая кислотность (volatile_acidity) по классам")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Обычное (0)", "Хорошее (1)"])
    plt.tight_layout()
    p2 = reports_dir / "02_alcohol_and_acidity.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Сегменты по крепости: доля хороших вин и размер группы
    work = df.copy()
    work["alcohol_seg"] = pd.cut(
        work["alcohol"],
        bins=[0, 9.5, BASELINE_ALCOHOL, 20],
        labels=["<9.5%", "9.5-11%", ">=11%"],
        right=False,
    )
    seg = work.groupby("alcohol_seg", observed=False).agg(n=("target", "size"), share=("target", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=seg, x="alcohol_seg", y="share", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Доля хороших вин в сегментах по крепости")
    ax.set_xlabel("Сегмент крепости")
    ax.set_ylabel("Доля (quality >= 6)")
    for idx, row in seg.iterrows():
        ax.text(idx, row["share"] + 0.03, f"{row['share']:.1%}\n(n={row['n']})", ha="center")
    plt.tight_layout()
    p3 = reports_dir / "03_alcohol_segments.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Проверка парадокса Симпсона: сахар по всей выборке и внутри red/white
    work["sugar_seg"] = np.where(
        work["residual_sugar"] > work["residual_sugar"].median(),
        "Сладкое (> мед.)",
        "Сухое (<= мед.)",
    )
    overall = work.groupby("sugar_seg")["target"].mean().reset_index()
    overall["wine_type"] = "все вместе"
    by_type = work.groupby(["wine_type", "sugar_seg"])["target"].mean().reset_index()
    simpson_df = pd.concat([overall, by_type], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=simpson_df, x="wine_type", y="target", hue="sugar_seg", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Проверка парадокса Симпсона: сахар в целом и внутри red / white")
    ax.set_xlabel("Срез")
    ax.set_ylabel("Доля хороших вин")
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2, p.get_height() + 0.02), ha="center", fontsize=8)
    plt.tight_layout()
    p4 = reports_dir / "04_simpson_check.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Корреляции числовых признаков с target
    corr = df[NUM_FEATURES + ["target"]].corr()["target"].drop("target").sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    corr.plot(kind="barh", ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Корреляция признаков с хорошим качеством (quality >= 6)")
    ax.set_xlabel("Корреляция Пирсона")
    plt.tight_layout()
    p5 = reports_dir / "05_feature_correlations.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    return saved


if __name__ == "__main__":
    raw_df = load_raw_wine()
    df, clean_info = clean_wine_data(raw_df)
    print("=== СЕГМЕНТЫ И СРЕЗЫ ===")
    for name, table in build_segments_summary(df).items():
        print(f"\n--- {name} ---")
        print(table.round(3))

    print("\n=== ПРОВЕРКА ГИПОТЕЗ (поправка Холма) ===")
    hyp = test_hypotheses(df)
    print(hyp.to_string(index=False))

    files = save_eda_charts(df)
    print("\nСохранены графики:", [f.name for f in files])