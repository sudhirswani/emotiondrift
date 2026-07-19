from pathlib import Path

import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.analysis.feature_importance import (
    FeatureImportanceAnalyzer,
)


def make_binary_data() -> tuple[
    pd.DataFrame,
    pd.Series,
]:
    X = pd.DataFrame(
        {
            "drift_score": [
                0.05,
                0.10,
                0.15,
                0.20,
                0.25,
                0.30,
                0.70,
                0.75,
                0.80,
                0.85,
                0.90,
                0.95,
            ],
            "flow_variability": [
                0.10,
                0.12,
                0.18,
                0.20,
                0.22,
                0.28,
                1.20,
                1.30,
                1.40,
                1.50,
                1.60,
                1.70,
            ],
            "distress_count": [
                0,
                0,
                1,
                0,
                1,
                1,
                3,
                4,
                4,
                5,
                5,
                6,
            ],
        }
    )

    y = pd.Series(
        [0] * 6 + [1] * 6,
        name="intervention_worthy",
    )

    return X, y


def make_analyzer(
    tmp_path: Path,
) -> FeatureImportanceAnalyzer:
    return FeatureImportanceAnalyzer(
        output_directory=str(tmp_path)
    )


def test_logistic_regression_feature_importance(
    tmp_path: Path,
):
    X, y = make_binary_data()

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )

    model.fit(X, y)

    analyzer = make_analyzer(
        tmp_path
    )

    result = analyzer.analyze(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    assert len(result) == X.shape[1]

    assert result.columns.tolist() == [
        "rank",
        "feature",
        "importance",
        "scaled_importance",
        "absolute_importance",
        "normalized_importance",
    ]

    assert (
        result["absolute_importance"]
        .is_monotonic_decreasing
    )

    # Scale-adjusted coefficients should be available
    assert "scaled_importance" in result.columns

    # The scaled importance should preserve the sign
    assert (
        result["scaled_importance"]
        * result["importance"]
        >= 0
    ).all()

    assert result[
        "normalized_importance"
    ].sum() == pytest.approx(
        100.0,
        abs=1e-6,
    )

    assert result["rank"].tolist() == [
        1,
        2,
        3,
    ]


def test_normalized_importance_sums_to_100(
    tmp_path: Path,
):
    X, y = make_binary_data()

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    model.fit(X, y)

    analyzer = make_analyzer(
        tmp_path
    )

    result = analyzer.analyze(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="combined",
        model_name="Logistic Regression",
    )

    assert result[
        "normalized_importance"
    ].sum() == pytest.approx(
        100.0,
        abs=1e-6,
    )


def test_random_forest_uses_permutation_importance(
    tmp_path: Path,
):
    X, y = make_binary_data()

    model = RandomForestClassifier(
        n_estimators=20,
        max_depth=4,
        class_weight="balanced",
        random_state=42,
    )

    model.fit(X, y)

    analyzer = make_analyzer(
        tmp_path
    )

    result = analyzer.analyze(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="temporal",
        model_name="Random Forest",
    )

    assert len(result) == X.shape[1]

    assert set(result["feature"]) == set(
        X.columns
    )

    assert (
        result["absolute_importance"] >= 0
    ).all()


def test_feature_importance_saves_csv_and_png(
    tmp_path: Path,
):
    X, y = make_binary_data()

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    model.fit(X, y)

    analyzer = make_analyzer(
        tmp_path
    )

    analyzer.analyze(
        model=model,
        X=X,
        y=y,
        dataset_name="Taskmaster TM1-TM4",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    expected_csv = (
        tmp_path
        / (
            "taskmaster_tm1_tm4_"
            "temporal_"
            "logistic_regression.csv"
        )
    )

    expected_png = (
        tmp_path
        / (
            "taskmaster_tm1_tm4_"
            "temporal_"
            "logistic_regression.png"
        )
    )

    assert expected_csv.exists()
    assert expected_png.exists()


def test_safe_filename():
    result = (
        FeatureImportanceAnalyzer
        ._safe_filename(
            "MultiWOZ 2.4 / Temporal"
        )
    )

    assert result == "multiwoz_2_4_temporal"


def test_zero_importance_normalization(
    tmp_path: Path,
):
    analyzer = make_analyzer(
        tmp_path
    )

    class ZeroCoefficientModel:
        coef_ = [[0.0, 0.0, 0.0]]

    X = pd.DataFrame(
        {
            "a": [0.0, 1.0],
            "b": [0.0, 1.0],
            "c": [0.0, 1.0],
        }
    )

    y = pd.Series(
        [0, 1]
    )

    result = analyzer.analyze(
        model=ZeroCoefficientModel(),
        X=X,
        y=y,
        dataset_name="Zero Test",
        feature_set="static",
        model_name="Logistic Regression",
    )

    assert (
        result["normalized_importance"] == 0.0
    ).all()