from pathlib import Path

import pandas as pd
import pytest

from src.reporting.label_sensitivity_reporter import (
    LabelSensitivityReporter,
)


@pytest.fixture
def distribution_dataframe() -> pd.DataFrame:
    """
    Create representative label-distribution results.

    The conservative scenario is deliberately marked as skipped
    because it contains too few positive samples for cross-validation.
    """

    return pd.DataFrame(
        [
            {
                "dataset_key": "abcd",
                "dataset_name": "ABCD",
                "scenario_key": "conservative",
                "scenario_name": "Conservative",
                "drift_threshold": 0.60,
                "flow_variability_threshold": 1.75,
                "coping_threshold": 2,
                "distress_threshold": 4,
                "total_samples": 1000,
                "positive_samples": 2,
                "negative_samples": 998,
                "positive_rate": 0.002,
                "cv_status": "skipped",
                "cv_skip_reason": (
                    "Scenario contains only 2 positive samples; "
                    "minimum required is 5."
                ),
            },
            {
                "dataset_key": "abcd",
                "dataset_name": "ABCD",
                "scenario_key": "baseline",
                "scenario_name": "Baseline",
                "drift_threshold": 0.50,
                "flow_variability_threshold": 1.50,
                "coping_threshold": 2,
                "distress_threshold": 3,
                "total_samples": 1000,
                "positive_samples": 12,
                "negative_samples": 988,
                "positive_rate": 0.012,
                "cv_status": "completed",
                "cv_skip_reason": "",
            },
            {
                "dataset_key": "abcd",
                "dataset_name": "ABCD",
                "scenario_key": "moderate",
                "scenario_name": "Moderate",
                "drift_threshold": 0.40,
                "flow_variability_threshold": 1.25,
                "coping_threshold": 2,
                "distress_threshold": 2,
                "total_samples": 1000,
                "positive_samples": 70,
                "negative_samples": 930,
                "positive_rate": 0.070,
                "cv_status": "completed",
                "cv_skip_reason": "",
            },
            {
                "dataset_key": "abcd",
                "dataset_name": "ABCD",
                "scenario_key": "liberal",
                "scenario_name": "Liberal",
                "drift_threshold": 0.30,
                "flow_variability_threshold": 1.00,
                "coping_threshold": 2,
                "distress_threshold": 2,
                "total_samples": 1000,
                "positive_samples": 217,
                "negative_samples": 783,
                "positive_rate": 0.217,
                "cv_status": "completed",
                "cv_skip_reason": "",
            },
            {
                "dataset_key": "multiwoz24",
                "dataset_name": "MultiWOZ 2.4",
                "scenario_key": "baseline",
                "scenario_name": "Baseline",
                "drift_threshold": 0.50,
                "flow_variability_threshold": 1.50,
                "coping_threshold": 2,
                "distress_threshold": 3,
                "total_samples": 800,
                "positive_samples": 12,
                "negative_samples": 788,
                "positive_rate": 0.015,
                "cv_status": "completed",
                "cv_skip_reason": "",
            },
        ]
    )


@pytest.fixture
def summary_dataframe() -> pd.DataFrame:
    """
    Create representative repeated-CV summary results.

    There is no conservative row because that scenario was skipped.
    """

    rows = []

    metric_values = {
        "accuracy": 0.999,
        "balanced_accuracy": 0.930,
        "precision": 1.000,
        "recall": 0.862,
        "f1": 0.923,
        "roc_auc": 0.999,
        "pr_auc": 0.998,
    }

    for scenario_key, scenario_name in [
        ("baseline", "Baseline"),
        ("moderate", "Moderate"),
        ("liberal", "Liberal"),
    ]:
        for metric, mean_value in metric_values.items():
            rows.append(
                {
                    "dataset_key": "abcd",
                    "dataset_name": "ABCD",
                    "scenario_key": scenario_key,
                    "scenario_name": scenario_name,
                    "feature_set": "combined",
                    "model_name": "Random Forest",
                    "n_folds": 15,
                    "metric": metric,
                    "mean": mean_value,
                    "std": 0.025,
                    "min": max(
                        0.0,
                        mean_value - 0.05,
                    ),
                    "max": min(
                        1.0,
                        mean_value + 0.05,
                    ),
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def sensitivity_input_directory(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> Path:
    """
    Save representative runner outputs into a temporary directory.
    """

    input_directory = (
        tmp_path
        / "label_sensitivity"
    )

    input_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    distribution_dataframe.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    return input_directory


def test_reporter_uses_explicit_directories(
    tmp_path: Path,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    output_directory = (
        tmp_path
        / "output"
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=output_directory,
    )

    assert (
        reporter.input_directory
        == input_directory
    )

    assert (
        reporter.output_directory
        == output_directory
    )


def test_invalid_image_format_raises_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_config_get(
        key: str,
        default=None,
    ):
        if (
            key
            == "label_sensitivity.reporter.image_format"
        ):
            return "jpeg"

        return default

    monkeypatch.setattr(
        "src.reporting.label_sensitivity_reporter.Config.get",
        fake_config_get,
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported label-sensitivity "
            "image format"
        ),
    ):
        LabelSensitivityReporter(
            input_directory=tmp_path,
            output_directory=tmp_path
            / "output",
        )


def test_load_results_raises_when_input_directory_missing(
    tmp_path: Path,
) -> None:
    reporter = LabelSensitivityReporter(
        input_directory=(
            tmp_path
            / "missing"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "Label-sensitivity input "
            "directory was not found"
        ),
    ):
        reporter.load_results()


def test_load_results_raises_when_distribution_file_missing(
    tmp_path: Path,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match="Label-distribution file was not found",
    ):
        reporter.load_results()


def test_load_results_raises_when_summary_file_missing(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    distribution_dataframe.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "Label-sensitivity summary file "
            "was not found"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_empty_distribution_file(
    tmp_path: Path,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    (
        input_directory
        / "label_distribution.csv"
    ).write_text(
        "",
        encoding="utf-8",
    )

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match="Label-distribution file is empty",
    ):
        reporter.load_results()


def test_load_results_rejects_missing_distribution_columns(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    invalid_distribution = (
        distribution_dataframe.drop(
            columns=[
                "positive_rate",
            ]
        )
    )

    invalid_distribution.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Label-distribution file is "
            "missing columns"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_missing_summary_columns(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    distribution_dataframe.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    invalid_summary = (
        summary_dataframe.drop(
            columns=[
                "mean",
            ]
        )
    )

    invalid_summary.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Label-sensitivity summary file "
            "is missing columns"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_duplicate_distribution_rows(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    duplicated_distribution = pd.concat(
        [
            distribution_dataframe,
            distribution_dataframe.iloc[
                [
                    0,
                ]
            ],
        ],
        ignore_index=True,
    )

    duplicated_distribution.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Duplicate label-distribution "
            "rows were found"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_invalid_cv_status(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    invalid_distribution = (
        distribution_dataframe.copy()
    )

    invalid_distribution.loc[
        0,
        "cv_status",
    ] = "failed"

    invalid_distribution.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    summary_dataframe.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match="Unsupported cv_status values",
    ):
        reporter.load_results()


def test_load_results_rejects_duplicate_summary_metric_rows(
    tmp_path: Path,
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    input_directory = (
        tmp_path
        / "input"
    )

    input_directory.mkdir()

    distribution_dataframe.to_csv(
        input_directory
        / "label_distribution.csv",
        index=False,
    )

    duplicated_summary = pd.concat(
        [
            summary_dataframe,
            summary_dataframe.iloc[
                [
                    0,
                ]
            ],
        ],
        ignore_index=True,
    )

    duplicated_summary.to_csv(
        input_directory
        / "label_sensitivity_summary.csv",
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Duplicate label-sensitivity "
            "summary rows were found"
        ),
    ):
        reporter.load_results()


def test_load_results_preserves_scientific_scenario_order(
    sensitivity_input_directory: Path,
    tmp_path: Path,
) -> None:
    reporter = LabelSensitivityReporter(
        input_directory=(
            sensitivity_input_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    distributions, summary = (
        reporter.load_results()
    )

    abcd_scenarios = (
        distributions.loc[
            distributions[
                "dataset_key"
            ]
            == "abcd",
            "scenario_key",
        ]
        .tolist()
    )

    assert abcd_scenarios == [
        "conservative",
        "baseline",
        "moderate",
        "liberal",
    ]

    assert not summary.empty


def test_create_distribution_table_contains_required_columns(
    distribution_dataframe: pd.DataFrame,
) -> None:
    table = (
        LabelSensitivityReporter
        .create_distribution_table(
            distribution_dataframe
        )
    )

    expected_columns = [
        "dataset_name",
        "scenario_name",
        "drift_threshold",
        "flow_variability_threshold",
        "coping_threshold",
        "distress_threshold",
        "total_samples",
        "positive_samples",
        "negative_samples",
        "positive_rate",
        "positive_rate_percent",
        "cv_status",
        "cv_skip_reason",
    ]

    assert (
        table.columns.tolist()
        == expected_columns
    )

    conservative_row = table[
        (
            table["dataset_name"]
            == "ABCD"
        )
        & (
            table["scenario_name"]
            == "Conservative"
        )
    ].iloc[0]

    assert (
        conservative_row[
            "positive_rate_percent"
        ]
        == pytest.approx(
            0.2
        )
    )

    assert (
        conservative_row["cv_status"]
        == "skipped"
    )


def test_create_metric_comparison_selects_requested_metric(
    summary_dataframe: pd.DataFrame,
) -> None:
    table = (
        LabelSensitivityReporter
        .create_metric_comparison(
            summary_results=(
                summary_dataframe
            ),
            metric="f1",
        )
    )

    assert set(
        table["metric"]
    ) == {
        "f1",
    }

    assert (
        table["scenario_name"].tolist()
        == [
            "Baseline",
            "Moderate",
            "Liberal",
        ]
    )

    assert (
        table.columns.tolist()
        == [
            "dataset_name",
            "scenario_name",
            "feature_set",
            "model_name",
            "n_folds",
            "metric",
            "mean",
            "std",
            "min",
            "max",
        ]
    )


def test_create_metric_comparison_rejects_unsupported_metric(
    summary_dataframe: pd.DataFrame,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Unsupported label-sensitivity "
            "comparison metric"
        ),
    ):
        (
            LabelSensitivityReporter
            .create_metric_comparison(
                summary_results=(
                    summary_dataframe
                ),
                metric="specificity",
            )
        )


def test_skipped_scenario_remains_in_distribution_but_not_metrics(
    distribution_dataframe: pd.DataFrame,
    summary_dataframe: pd.DataFrame,
) -> None:
    distribution_table = (
        LabelSensitivityReporter
        .create_distribution_table(
            distribution_dataframe
        )
    )

    f1_table = (
        LabelSensitivityReporter
        .create_metric_comparison(
            summary_results=(
                summary_dataframe
            ),
            metric="f1",
        )
    )

    assert "Conservative" in (
        distribution_table[
            "scenario_name"
        ].tolist()
    )

    assert "Conservative" not in (
        f1_table[
            "scenario_name"
        ].tolist()
    )


def test_run_generates_all_report_outputs(
    sensitivity_input_directory: Path,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "reporter"
    )

    reporter = LabelSensitivityReporter(
        input_directory=(
            sensitivity_input_directory
        ),
        output_directory=(
            output_directory
        ),
    )

    outputs = reporter.run()

    expected_keys = {
        "complete_summary",
        "distribution_summary",
        "f1_comparison",
        "pr_auc_comparison",
        "markdown_report",
        "positive_rate_plot",
        "f1_comparison_plot",
        "pr_auc_comparison_plot",
    }

    assert set(
        outputs
    ) == expected_keys

    for output_path in outputs.values():
        assert output_path.exists()

        assert (
            output_path.parent
            == output_directory
        )


def test_markdown_report_contains_scientific_interpretation_note(
    sensitivity_input_directory: Path,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "reporter"
    )

    reporter = LabelSensitivityReporter(
        input_directory=(
            sensitivity_input_directory
        ),
        output_directory=(
            output_directory
        ),
    )

    outputs = reporter.run()

    markdown = outputs[
        "markdown_report"
    ].read_text(
        encoding="utf-8"
    )

    assert (
        "# Label Sensitivity Analysis"
        in markdown
    )

    assert (
        "synthetic labeling heuristic"
        in markdown.lower()
    )

    assert (
        "clinical prediction"
        in markdown.lower()
    )

    assert (
        "Conservative"
        in markdown
    )

    assert (
        "F1"
        in markdown
    )

    assert (
        "PR-AUC"
        in markdown
    )

def test_load_results_accepts_small_floating_point_metric_error(
    sensitivity_input_directory: Path,
    tmp_path: Path,
) -> None:
    """
    Metric values may exceed 1.0 by a tiny floating-point error,
    for example 1.0000000000000002.
    """

    summary_path = (
        sensitivity_input_directory
        / "label_sensitivity_summary.csv"
    )

    summary = pd.read_csv(
        summary_path
    )

    summary.loc[
        summary["metric"] == "pr_auc",
        "max",
    ] = 1.0000000000000002

    summary.loc[
        summary["metric"] == "pr_auc",
        "mean",
    ] = 1.0000000000000002

    summary.to_csv(
        summary_path,
        index=False,
    )

    reporter = LabelSensitivityReporter(
        input_directory=(
            sensitivity_input_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    distributions, loaded_summary = (
        reporter.load_results()
    )

    assert not distributions.empty
    assert not loaded_summary.empty

    assert (
        loaded_summary["mean"].max()
        <= 1.0
    )

    assert (
        loaded_summary["max"].max()
        <= 1.0
    )