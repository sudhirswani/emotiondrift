from pathlib import Path

import pandas as pd
import pytest

from src.reporting.threshold_reporter import (
    ThresholdReporter,
)


def make_comparison_dataframe(
    default_f1: float = 0.50,
    optimized_f1: float = 0.25,
    optimized_threshold: float = 0.135,
) -> pd.DataFrame:
    """
    Create one default-versus-optimized threshold comparison.

    Defaults intentionally represent a negative F1 change so the
    reporter is tested against the ABCD temporal-style outcome.
    """

    return pd.DataFrame(
        [
            {
                "threshold_type": "default",
                "threshold": 0.50,
                "test_samples": 100,
                "actual_positive": 4,
                "predicted_positive": 4,
                "true_negative": 94,
                "false_positive": 2,
                "false_negative": 2,
                "true_positive": 2,
                "accuracy": 0.96,
                "balanced_accuracy": 0.739583,
                "precision": 0.50,
                "recall": 0.50,
                "f1": default_f1,
                "specificity": 0.979167,
                "utility": 0.90,
            },
            {
                "threshold_type": "optimized",
                "threshold": optimized_threshold,
                "test_samples": 100,
                "actual_positive": 4,
                "predicted_positive": 12,
                "true_negative": 86,
                "false_positive": 10,
                "false_negative": 2,
                "true_positive": 2,
                "accuracy": 0.88,
                "balanced_accuracy": 0.697917,
                "precision": 1.0 / 6.0,
                "recall": 0.50,
                "f1": optimized_f1,
                "specificity": 86.0 / 96.0,
                "utility": -0.50,
            },
        ]
    )


def make_selected_dataframe(
    threshold: float = 0.135,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "threshold": threshold,
                "precision": 0.20,
                "recall": 0.80,
                "f1": 0.32,
                "objective_value": 0.32,
                "meets_constraints": True,
            }
        ]
    )


def write_experiment_files(
    directory: Path,
    base_name: str,
    default_f1: float = 0.50,
    optimized_f1: float = 0.25,
    threshold: float = 0.135,
) -> tuple[Path, Path]:
    comparison_path = (
        directory
        / f"{base_name}_threshold_comparison.csv"
    )

    selected_path = (
        directory
        / f"{base_name}_selected_threshold.csv"
    )

    make_comparison_dataframe(
        default_f1=default_f1,
        optimized_f1=optimized_f1,
        optimized_threshold=threshold,
    ).to_csv(
        comparison_path,
        index=False,
    )

    make_selected_dataframe(
        threshold=threshold,
    ).to_csv(
        selected_path,
        index=False,
    )

    return comparison_path, selected_path


def make_reporter(
    tmp_path: Path,
) -> ThresholdReporter:
    return ThresholdReporter(
        input_directory=tmp_path,
        output_directory=(
            tmp_path / "reporter"
        ),
    )


def test_discover_comparison_files(
    tmp_path: Path,
):
    first_path, _ = write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
    )

    second_path, _ = write_experiment_files(
        tmp_path,
        (
            "taskmaster_tm1_tm4_"
            "combined_random_forest"
        ),
        default_f1=0.75,
        optimized_f1=1.00,
        threshold=0.245,
    )

    reporter = make_reporter(
        tmp_path
    )

    files = (
        reporter.discover_comparison_files()
    )

    assert files == sorted(
        [
            first_path,
            second_path,
        ]
    )


def test_selected_path_is_derived_from_comparison():
    comparison_path = Path(
        "abcd_temporal_random_forest_"
        "threshold_comparison.csv"
    )

    selected_path = (
        ThresholdReporter
        ._selected_path_from_comparison(
            comparison_path
        )
    )

    assert selected_path.name == (
        "abcd_temporal_random_forest_"
        "selected_threshold.csv"
    )


@pytest.mark.parametrize(
    (
        "base_name",
        "expected_dataset",
        "expected_feature_set",
        "expected_model",
    ),
    [
        (
            "abcd_temporal_random_forest",
            "abcd",
            "temporal",
            "Random Forest",
        ),
        (
            (
                "multiwoz_2_4_combined_"
                "random_forest"
            ),
            "multiwoz_2_4",
            "combined",
            "Random Forest",
        ),
        (
            (
                "taskmaster_tm1_tm4_"
                "temporal_logistic_regression"
            ),
            "taskmaster_tm1_tm4",
            "temporal",
            "Logistic Regression",
        ),
    ],
)
def test_parse_experiment_identity(
    base_name: str,
    expected_dataset: str,
    expected_feature_set: str,
    expected_model: str,
):
    (
        dataset_key,
        feature_set,
        model_name,
    ) = (
        ThresholdReporter
        ._parse_experiment_identity(
            base_name
        )
    )

    assert dataset_key == expected_dataset
    assert feature_set == expected_feature_set
    assert model_name == expected_model


def test_load_results_calculates_metric_changes(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
        default_f1=0.50,
        optimized_f1=0.25,
        threshold=0.135,
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    assert len(results) == 1

    row = results.iloc[0]

    assert row["dataset_name"] == "ABCD"
    assert row["feature_set"] == "temporal"
    assert row["model_name"] == "Random Forest"

    assert row["default_threshold"] == (
        pytest.approx(0.50)
    )

    assert row["optimized_threshold"] == (
        pytest.approx(0.135)
    )

    assert row["f1_change"] == (
        pytest.approx(-0.25)
    )

    assert row["precision_change"] == (
        pytest.approx(
            (1.0 / 6.0) - 0.50
        )
    )

    assert row["recall_change"] == (
        pytest.approx(0.0)
    )


def test_negative_f1_change_is_retained(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
        default_f1=0.50,
        optimized_f1=0.25,
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    assert results.iloc[0]["f1_change"] < 0

    assert (
        results.iloc[0][
            "f1_relative_change_percent"
        ]
        == pytest.approx(-50.0)
    )


def test_zero_default_f1_uses_missing_relative_change(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        (
            "multiwoz_2_4_combined_"
            "random_forest"
        ),
        default_f1=0.0,
        optimized_f1=2.0 / 3.0,
        threshold=0.245,
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    assert pd.isna(
        results.iloc[0][
            "f1_relative_change_percent"
        ]
    )


def test_create_dissertation_table(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    table = (
        reporter.create_dissertation_table(
            results
        )
    )

    assert len(table) == 1

    assert table.columns.tolist() == [
        "dataset_name",
        "feature_set",
        "model_name",
        "actual_positive",
        "default_threshold",
        "optimized_threshold",
        "default_precision",
        "optimized_precision",
        "precision_change",
        "default_recall",
        "optimized_recall",
        "recall_change",
        "default_f1",
        "optimized_f1",
        "f1_change",
        "default_false_positive",
        "optimized_false_positive",
        "default_false_negative",
        "optimized_false_negative",
    ]


def test_save_reports_generates_all_outputs(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    table = (
        reporter.create_dissertation_table(
            results
        )
    )

    generated = reporter.save_reports(
        results=results,
        dissertation_table=table,
    )

    assert set(generated) == {
        "complete_summary",
        "dissertation_table",
        "markdown_table",
        "f1_improvement_plot",
        "default_vs_optimized_plot",
    }

    for output_path in generated.values():
        assert output_path.exists()


def test_run_generates_reports(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
    )

    reporter = make_reporter(
        tmp_path
    )

    generated = reporter.run()

    assert (
        generated["dissertation_table"]
        .exists()
    )

    assert (
        generated["markdown_table"]
        .exists()
    )


def test_missing_selected_threshold_file_is_rejected(
    tmp_path: Path,
):
    comparison_path = (
        tmp_path
        / (
            "abcd_temporal_random_forest_"
            "threshold_comparison.csv"
        )
    )

    make_comparison_dataframe().to_csv(
        comparison_path,
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="selected-threshold file",
    ):
        reporter.load_results()


def test_selected_threshold_mismatch_is_rejected(
    tmp_path: Path,
):
    write_experiment_files(
        tmp_path,
        "abcd_temporal_random_forest",
        threshold=0.135,
    )

    selected_path = (
        tmp_path
        / (
            "abcd_temporal_random_forest_"
            "selected_threshold.csv"
        )
    )

    make_selected_dataframe(
        threshold=0.25,
    ).to_csv(
        selected_path,
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match=(
            "Selected threshold does not match"
        ),
    ):
        reporter.load_results()


def test_invalid_threshold_types_are_rejected(
    tmp_path: Path,
):
    comparison_path, _ = (
        write_experiment_files(
            tmp_path,
            "abcd_temporal_random_forest",
        )
    )

    invalid = pd.read_csv(
        comparison_path
    )

    invalid.loc[
        invalid["threshold_type"]
        == "optimized",
        "threshold_type",
    ] = "alternative"

    invalid.to_csv(
        comparison_path,
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match=(
            "exactly one default and one optimized"
        ),
    ):
        reporter.load_results()


def test_duplicate_threshold_types_are_rejected(
    tmp_path: Path,
):
    comparison_path, _ = (
        write_experiment_files(
            tmp_path,
            "abcd_temporal_random_forest",
        )
    )

    duplicate = pd.read_csv(
        comparison_path
    )

    duplicate.loc[
        1,
        "threshold_type",
    ] = "default"

    duplicate.to_csv(
        comparison_path,
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match=(
            "exactly one default and one optimized"
        ),
    ):
        reporter.load_results()


def test_discover_rejects_empty_directory(
    tmp_path: Path,
):
    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "No threshold comparison files"
        ),
    ):
        reporter.discover_comparison_files()