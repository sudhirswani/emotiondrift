import pandas as pd

from src.reporting.experiment_reporter import (
    ExperimentReporter,
)


def make_reporter() -> ExperimentReporter:
    reporter = ExperimentReporter.__new__(
        ExperimentReporter
    )

    reporter.primary_metric = "pr_auc"

    return reporter


def make_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset_name": [
                "ABCD",
                "ABCD",
                "ABCD",
                "ABCD",
            ],
            "feature_set": [
                "static",
                "static",
                "temporal",
                "temporal",
            ],
            "model_name": [
                "Logistic Regression",
                "Random Forest",
                "Logistic Regression",
                "Random Forest",
            ],
            "test_samples": [
                100,
                100,
                100,
                100,
            ],
            "actual_positive": [
                5,
                5,
                5,
                5,
            ],
            "true_negative": [
                80,
                90,
                85,
                94,
            ],
            "false_positive": [
                15,
                5,
                10,
                1,
            ],
            "false_negative": [
                2,
                5,
                0,
                1,
            ],
            "true_positive": [
                3,
                0,
                5,
                4,
            ],
            "accuracy": [
                0.83,
                0.90,
                0.90,
                0.98,
            ],
            "balanced_accuracy": [
                0.72,
                0.47,
                0.95,
                0.89,
            ],
            "precision": [
                0.17,
                0.0,
                0.33,
                0.80,
            ],
            "recall": [
                0.60,
                0.0,
                1.0,
                0.80,
            ],
            "f1": [
                0.26,
                0.0,
                0.50,
                0.80,
            ],
            "specificity": [
                0.84,
                0.95,
                0.89,
                0.99,
            ],
            "roc_auc": [
                0.70,
                0.65,
                0.98,
                0.99,
            ],
            "pr_auc": [
                0.10,
                0.05,
                0.40,
                0.60,
            ],
        }
    )


def test_create_summary_table():
    reporter = make_reporter()

    summary = reporter.create_summary_table(
        make_results()
    )

    assert len(summary) == 4

    assert "pr_auc" in summary.columns

    assert "true_positive" in summary.columns


def test_static_temporal_comparison():
    reporter = make_reporter()

    comparison = (
        reporter.create_static_temporal_comparison(
            make_results()
        )
    )

    logistic_row = comparison[
        comparison["model_name"]
        == "Logistic Regression"
    ].iloc[0]

    assert (
        logistic_row["static_pr_auc"]
        == 0.10
    )

    assert (
        logistic_row["temporal_pr_auc"]
        == 0.40
    )

    assert (
        logistic_row["absolute_improvement"]
        == 0.30
    )


def test_best_models_selected_by_pr_auc():
    reporter = make_reporter()

    best_models = (
        reporter.create_best_models_table(
            make_results()
        )
    )

    static_best = best_models[
        best_models["feature_set"]
        == "static"
    ].iloc[0]

    temporal_best = best_models[
        best_models["feature_set"]
        == "temporal"
    ].iloc[0]

    assert (
        static_best["model_name"]
        == "Logistic Regression"
    )

    assert (
        temporal_best["model_name"]
        == "Random Forest"
    )