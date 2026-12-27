import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import ALL_FEATURES, RANDOM_STATE
from src.data import clean_wine_data, load_raw_wine
from src.features import build_preprocessor


def test_clean_data_no_nulls_or_duplicates():
    raw = load_raw_wine()
    df, report = clean_wine_data(raw)
    assert report["clean_rows"] >= 5000
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0


def test_pipeline_fit_and_predict_range():
    df, _ = clean_wine_data(load_raw_wine())
    sub = df.head(300)
    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(sub[ALL_FEATURES], sub["target"])
    proba = pipe.predict_proba(sub[ALL_FEATURES].head(10))[:, 1]
    assert proba.shape == (10,)
    assert ((proba >= 0.0) & (proba <= 1.0)).all()


def test_no_leakage_across_batch_rows():
    """Предсказание для первой строки не должно зависеть от остальных строк при инференсе."""
    df, _ = clean_wine_data(load_raw_wine())
    train_df = df.iloc[:300]
    test_df = df.iloc[300:320].copy()

    pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ]
    )
    pipe.fit(train_df[ALL_FEATURES], train_df["target"])

    p_batch = pipe.predict_proba(test_df[ALL_FEATURES])[:, 1][0]
    p_single = pipe.predict_proba(test_df[ALL_FEATURES].iloc[[0]])[:, 1][0]
    assert np.isclose(p_batch, p_single)


def test_reproducibility_with_fixed_seed():
    df, _ = clean_wine_data(load_raw_wine())
    sub = df.head(250)

    def run_once():
        pipe = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
            ]
        )
        pipe.fit(sub[ALL_FEATURES], sub["target"])
        return pipe.predict_proba(sub[ALL_FEATURES].head(5))[:, 1]

    assert np.allclose(run_once(), run_once())