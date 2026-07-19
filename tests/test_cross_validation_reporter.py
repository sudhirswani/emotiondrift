from pathlib import Path

import pandas as pd
import pytest

from src.reporting.cross_validation_reporter import (
    CrossValidationReporter,
)


def make_summary_dataframe() -> pd.DataFrame:
    rows = []

    for metric, mean, std in [
        ("precision", 0.10, 0.01),
        ("recall", 1.00, 0.00),
        ("f1", 0.18, 0.02),
        ("balanced_accuracy", 0.99, 0.001),
        ("roc_auc", 0.998, 0.001),
        ("pr_auc", 0.30, 0.08),
    ]:
        rows.append(
            {
                "dataset_name": "Taskmaster TM1-TM4",
                "feature_set": "temporal",
                "model_name": "Logistic Regression",
                "metric": metric,
                "n_folds": 10,
                "mean": mean,
                "std": std,
                "min": max(0.0, mean - std),
                "max": min(1.0, mean + std),
                "ci_95_lower": max(
                    0.0,
                    mean - 0.02,
                ),
                "ci_95_upper": min(
                    1.0,
                    mean + 0.02,
                ),
            }
        )

    return pd.DataFrame(rows)


def test_discover_summary_files_excludes_consolidated_file(
    tmp_path: Path,
):
    individual_path = (
        tmp_path
        / (
            "taskmaster_temporal_"
            "logistic_regression_cv_summary.csv"
        )
    )

    consolidated_path = (
        tmp_path
        / "cv_summary.csv"
    )

    make_summary_dataframe().to_csv(
        individual_path,
        index=False,
    )

    make_summary_dataframe().to_csv(
        consolidated_path,
        index=False,
    )

    reporter = CrossValidationReporter(
        input_directory=tmp_path,
        output_filename="cv_summary.csv",
    )

    files = reporter.discover_summary_files()

    assert files == [individual_path]


def test_load_summaries_combines_files(
    tmp_path: Path,
):
    first = make_summary_dataframe()

    second = make_summary_dataframe().copy()
    second["dataset_name"] = "ABCD"

    first.to_csv(
        tmp_path / "taskmaster_cv_summary.csv",
        index=False,
    )

    second.to_csv(
        tmp_path / "abcd_cv_summary.csv",
        index=False,
    )

    reporter = CrossValidationReporter(
        input_directory=tmp_path,
    )

    combined = reporter.load_summaries()

    assert len(combined) == 12
    assert combined["dataset_name"].nunique() == 2
    assert "source_file" in combined.columns


def test_create_wide_summary():
    reporter = CrossValidationReporter.__new__(
        CrossValidationReporter
    )

    combined = make_summary_dataframe()

    wide = reporter.create_wide_summary(
        combined
    )

    assert len(wide) == 1
    assert "pr_auc_mean" in wide.columns
    assert "pr_auc_std" in wide.columns
    assert "f1_mean" in wide.columns


def test_create_primary_metric_table():
    reporter = CrossValidationReporter.__new__(
        CrossValidationReporter
    )

    combined = make_summary_dataframe()

    primary = reporter.create_primary_metric_table(
        combined,
        primary_metric="pr_auc",
    )

    assert len(primary) == 1
    assert primary.iloc[0]["mean"] == 0.30
    assert primary.iloc[0]["std"] == 0.08


def test_rejects_duplicate_results_across_files(
    tmp_path: Path,
):
    dataframe = make_summary_dataframe()

    dataframe.to_csv(
        tmp_path / "first_cv_summary.csv",
        index=False,
    )

    dataframe.to_csv(
        tmp_path / "second_cv_summary.csv",
        index=False,
    )

    reporter = CrossValidationReporter(
        input_directory=tmp_path,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate cross-validation results",
    ):
        reporter.load_summaries()