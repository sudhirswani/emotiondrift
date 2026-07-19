import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from src.evaluation.cross_validator import (
    CrossValidator,
)


def make_binary_data() -> tuple[
    pd.DataFrame,
    pd.Series,
]:
    negative_count = 80
    positive_count = 20

    X = pd.DataFrame(
        {
            "feature_1": (
                [0.1] * negative_count
                + [0.9] * positive_count
            ),
            "feature_2": (
                [0.2] * negative_count
                + [0.8] * positive_count
            ),
        }
    )

    y = pd.Series(
        [0] * negative_count
        + [1] * positive_count,
        name="intervention_worthy",
    )

    return X, y


def test_repeated_stratified_cv_generates_all_folds():
    X, y = make_binary_data()

    validator = CrossValidator(
        n_splits=5,
        n_repeats=2,
        random_state=42,
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
    )

    folds, summary = validator.evaluate(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="temporal",
        model_name="Logistic Regression",
        save_results=False,
    )

    assert len(folds) == 10

    assert folds["repeat"].nunique() == 2
    assert folds["fold"].nunique() == 5

    assert set(summary["metric"]) == set(
        CrossValidator.METRIC_COLUMNS
    )


def test_each_fold_preserves_positive_examples():
    X, y = make_binary_data()

    validator = CrossValidator(
        n_splits=5,
        n_repeats=1,
        random_state=42,
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
    )

    folds, _ = validator.evaluate(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="static",
        model_name="Logistic Regression",
        save_results=False,
    )

    assert (
        folds["actual_positive"]
        == 4
    ).all()


def test_summary_contains_mean_and_standard_deviation():
    X, y = make_binary_data()

    validator = CrossValidator(
        n_splits=5,
        n_repeats=1,
        random_state=42,
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
    )

    _, summary = validator.evaluate(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="combined",
        model_name="Logistic Regression",
        save_results=False,
    )

    pr_auc = summary[
        summary["metric"] == "pr_auc"
    ].iloc[0]

    assert 0.0 <= pr_auc["mean"] <= 1.0
    assert pr_auc["std"] >= 0.0
    assert (
        pr_auc["ci_95_lower"]
        <= pr_auc["mean"]
        <= pr_auc["ci_95_upper"]
    )


def test_rejects_more_folds_than_minority_samples():
    X = pd.DataFrame(
        {
            "feature": list(range(12)),
        }
    )

    y = pd.Series(
        [0] * 10 + [1] * 2
    )

    validator = CrossValidator(
        n_splits=5,
        n_repeats=1,
    )

    model = LogisticRegression(
        max_iter=1000,
    )

    with pytest.raises(
        ValueError,
        match="minority class",
    ):
        validator.evaluate(
            model=model,
            X=X,
            y=y,
            dataset_name="Small Dataset",
            feature_set="temporal",
            model_name="Logistic Regression",
            save_results=False,
        )


def test_saves_fold_and_summary_files(
    tmp_path,
):
    X, y = make_binary_data()

    validator = CrossValidator(
        n_splits=5,
        n_repeats=1,
        random_state=42,
        output_directory=tmp_path,
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
    )

    validator.evaluate(
        model=model,
        X=X,
        y=y,
        dataset_name="Test Dataset",
        feature_set="temporal",
        model_name="Logistic Regression",
        save_results=True,
    )

    assert (
        tmp_path
        / (
            "test_dataset_temporal_"
            "logistic_regression_cv_folds.csv"
        )
    ).exists()

    assert (
        tmp_path
        / (
            "test_dataset_temporal_"
            "logistic_regression_cv_summary.csv"
        )
    ).exists()