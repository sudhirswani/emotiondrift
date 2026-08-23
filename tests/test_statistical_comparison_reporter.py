from pathlib import Path

import pandas as pd
import pytest

from src.reporting.statistical_comparison_reporter import (
    StatisticalComparisonReporter,
)


@pytest.fixture
def comparison_dataframe() -> pd.DataFrame:
    """
    Create representative statistical-comparison results covering
    model and feature-set comparisons.
    """

    rows: list[dict] = []

    datasets = [
        (
            "abcd",
            "ABCD",
        ),
        (
            "multiwoz24",
            "MultiWOZ 2.4",
        ),
    ]

    metrics = [
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    for dataset_key, dataset_name in datasets:
        for feature_set in [
            "static",
            "combined",
        ]:
            for metric in metrics:
                rows.append(
                    {
                        "comparison_type": "model",
                        "dataset_key": dataset_key,
                        "dataset_name": dataset_name,
                        "feature_set": feature_set,
                        "model_name": None,
                        "baseline_name": (
                            "Logistic Regression"
                        ),
                        "comparison_name": (
                            "Random Forest"
                        ),
                        "metric": metric,
                        "observation_count": 15,
                        "baseline_mean": 0.70,
                        "baseline_std": 0.04,
                        "comparison_mean": 0.76,
                        "comparison_std": 0.03,
                        "mean_difference": 0.06,
                        "median_difference": 0.06,
                        "confidence_level": 0.95,
                        "confidence_interval_lower": (
                            0.03
                        ),
                        "confidence_interval_upper": (
                            0.09
                        ),
                        "wilcoxon_statistic": 8.0,
                        "p_value": 0.012,
                        "significance_level": 0.05,
                        "is_significant": True,
                        "paired_effect_size": 0.72,
                        "effect_size_magnitude": (
                            "medium"
                        ),
                        "improvement_direction": (
                            "comparison_better"
                        ),
                    }
                )

        for model_name in [
            "Logistic Regression",
            "Random Forest",
        ]:
            for (
                baseline_name,
                comparison_name,
                difference,
                p_value,
                is_significant,
            ) in [
                (
                    "static",
                    "combined",
                    0.08,
                    0.004,
                    True,
                ),
                (
                    "temporal",
                    "combined",
                    0.04,
                    0.031,
                    True,
                ),
                (
                    "lexical",
                    "combined",
                    0.02,
                    0.210,
                    False,
                ),
            ]:
                for metric in metrics:
                    rows.append(
                        {
                            "comparison_type": (
                                "feature_set"
                            ),
                            "dataset_key": (
                                dataset_key
                            ),
                            "dataset_name": (
                                dataset_name
                            ),
                            "feature_set": None,
                            "model_name": (
                                model_name
                            ),
                            "baseline_name": (
                                baseline_name
                            ),
                            "comparison_name": (
                                comparison_name
                            ),
                            "metric": metric,
                            "observation_count": 15,
                            "baseline_mean": 0.68,
                            "baseline_std": 0.05,
                            "comparison_mean": (
                                0.68
                                + difference
                            ),
                            "comparison_std": 0.04,
                            "mean_difference": (
                                difference
                            ),
                            "median_difference": (
                                difference
                            ),
                            "confidence_level": 0.95,
                            "confidence_interval_lower": (
                                difference
                                - 0.02
                            ),
                            "confidence_interval_upper": (
                                difference
                                + 0.02
                            ),
                            "wilcoxon_statistic": (
                                10.0
                            ),
                            "p_value": p_value,
                            "significance_level": 0.05,
                            "is_significant": (
                                is_significant
                            ),
                            "paired_effect_size": (
                                difference
                                * 10.0
                            ),
                            "effect_size_magnitude": (
                                "large"
                                if difference >= 0.08
                                else (
                                    "small"
                                    if difference < 0.05
                                    else "medium"
                                )
                            ),
                            "improvement_direction": (
                                "comparison_better"
                            ),
                        }
                    )

    return pd.DataFrame(
        rows
    )


@pytest.fixture
def comparison_input_path(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> Path:
    """
    Save representative statistical comparisons.
    """

    input_path = (
        tmp_path
        / "statistical_comparisons.csv"
    )

    comparison_dataframe.to_csv(
        input_path,
        index=False,
    )

    return input_path


def test_reporter_uses_explicit_paths(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "input.csv"
    )

    output_directory = (
        tmp_path
        / "output"
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=output_directory,
    )

    assert reporter.input_path == input_path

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
            == (
                "statistical_comparison."
                "reporter.image_format"
            )
        ):
            return "jpeg"

        return default

    monkeypatch.setattr(
        (
            "src.reporting."
            "statistical_comparison_reporter."
            "Config.get"
        ),
        fake_config_get,
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported statistical-comparison "
            "image format"
        ),
    ):
        StatisticalComparisonReporter(
            input_path=(
                tmp_path
                / "input.csv"
            ),
            output_directory=(
                tmp_path
                / "output"
            ),
        )


def test_load_results_raises_when_file_missing(
    tmp_path: Path,
) -> None:
    reporter = StatisticalComparisonReporter(
        input_path=(
            tmp_path
            / "missing.csv"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "Statistical-comparison result file "
            "was not found"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_empty_file(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "empty.csv"
    )

    input_path.write_text(
        "",
        encoding="utf-8",
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Statistical-comparison result file "
            "is empty"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_missing_columns(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> None:
    input_path = (
        tmp_path
        / "invalid.csv"
    )

    comparison_dataframe.drop(
        columns=[
            "p_value",
        ]
    ).to_csv(
        input_path,
        index=False,
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Statistical-comparison result file "
            "is missing columns"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_duplicate_rows(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> None:
    input_path = (
        tmp_path
        / "duplicate.csv"
    )

    duplicated = pd.concat(
        [
            comparison_dataframe,
            comparison_dataframe.iloc[
                [
                    0,
                ]
            ],
        ],
        ignore_index=True,
    )

    duplicated.to_csv(
        input_path,
        index=False,
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Duplicate statistical-comparison "
            "rows were found"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_invalid_comparison_type(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> None:
    input_path = (
        tmp_path
        / "invalid_type.csv"
    )

    invalid = comparison_dataframe.copy()

    invalid.loc[
        0,
        "comparison_type",
    ] = "dataset"

    invalid.to_csv(
        input_path,
        index=False,
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported statistical-comparison "
            "types"
        ),
    ):
        reporter.load_results()


def test_load_results_rejects_invalid_direction(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> None:
    input_path = (
        tmp_path
        / "invalid_direction.csv"
    )

    invalid = comparison_dataframe.copy()

    invalid.loc[
        0,
        "improvement_direction",
    ] = "unknown"

    invalid.to_csv(
        input_path,
        index=False,
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Unsupported improvement_direction "
            "values"
        ),
    ):
        reporter.load_results()


def test_load_results_accepts_small_floating_point_error(
    tmp_path: Path,
    comparison_dataframe: pd.DataFrame,
) -> None:
    input_path = (
        tmp_path
        / "floating_point.csv"
    )

    adjusted = comparison_dataframe.copy()

    adjusted.loc[
        0,
        "comparison_mean",
    ] = 1.0000000000000002

    adjusted.to_csv(
        input_path,
        index=False,
    )

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    loaded = reporter.load_results()

    assert (
        loaded[
            "comparison_mean"
        ].max()
        <= 1.0
    )


def test_load_results_sorts_deterministically(
    comparison_input_path: Path,
    tmp_path: Path,
) -> None:
    reporter = StatisticalComparisonReporter(
        input_path=(
            comparison_input_path
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    results = reporter.load_results()

    expected = results.sort_values(
        [
            "comparison_type",
            "dataset_name",
            "feature_set",
            "model_name",
            "baseline_name",
            "comparison_name",
            "metric",
        ],
        na_position="last",
    ).reset_index(
        drop=True
    )

    pd.testing.assert_frame_equal(
        results,
        expected,
    )


def test_create_summary_table_contains_required_columns(
    comparison_dataframe: pd.DataFrame,
) -> None:
    summary = (
        StatisticalComparisonReporter
        .create_summary_table(
            comparison_dataframe
        )
    )

    assert summary.columns.tolist() == [
        "comparison_type",
        "dataset_name",
        "feature_set",
        "model_name",
        "baseline_name",
        "comparison_name",
        "metric",
        "observation_count",
        "baseline_mean",
        "comparison_mean",
        "mean_difference",
        "confidence_interval_lower",
        "confidence_interval_upper",
        "p_value",
        "is_significant",
        "paired_effect_size",
        "effect_size_magnitude",
        "improvement_direction",
    ]


def test_create_significance_summary_counts_results(
    comparison_dataframe: pd.DataFrame,
) -> None:
    summary = (
        StatisticalComparisonReporter
        .create_significance_summary(
            comparison_dataframe
        )
    )

    assert summary.columns.tolist() == [
        "comparison_type",
        "metric",
        "comparison_count",
        "significant_count",
        "not_significant_count",
        "significant_rate",
        "significant_rate_percent",
    ]

    assert (
        summary[
            "comparison_count"
        ].sum()
        == len(
            comparison_dataframe
        )
    )

    assert (
        summary[
            "significant_count"
        ].sum()
        == int(
            comparison_dataframe[
                "is_significant"
            ].sum()
        )
    )


def test_create_effect_size_summary_groups_magnitudes(
    comparison_dataframe: pd.DataFrame,
) -> None:
    summary = (
        StatisticalComparisonReporter
        .create_effect_size_summary(
            comparison_dataframe
        )
    )

    assert summary.columns.tolist() == [
        "comparison_type",
        "metric",
        "effect_size_magnitude",
        "comparison_count",
        "mean_absolute_effect_size",
    ]

    assert set(
        summary[
            "effect_size_magnitude"
        ]
    ).issubset(
        {
            "negligible",
            "small",
            "medium",
            "large",
        }
    )


def test_create_significant_results_returns_only_significant_rows(
    comparison_dataframe: pd.DataFrame,
) -> None:
    significant = (
        StatisticalComparisonReporter
        .create_significant_results(
            comparison_dataframe
        )
    )

    assert not significant.empty

    assert (
        significant[
            "is_significant"
        ]
        .astype(bool)
        .all()
    )


def test_create_significant_results_sorts_by_p_value(
    comparison_dataframe: pd.DataFrame,
) -> None:
    significant = (
        StatisticalComparisonReporter
        .create_significant_results(
            comparison_dataframe
        )
    )

    assert (
        significant[
            "p_value"
        ].tolist()
        == sorted(
            significant[
                "p_value"
            ].tolist()
        )
    )


def test_plot_confidence_intervals_creates_file(
    comparison_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    reporter = StatisticalComparisonReporter(
        input_path=(
            tmp_path
            / "unused.csv"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    selected = comparison_dataframe[
        (
            comparison_dataframe[
                "comparison_type"
            ]
            == "model"
        )
        & (
            comparison_dataframe[
                "metric"
            ]
            == "f1"
        )
    ].copy()

    output_path = (
        reporter.plot_confidence_intervals(
            results=selected,
            comparison_type="model",
            metric="f1",
        )
    )

    assert output_path.exists()

    assert (
        output_path.name
        == (
            "model_f1_confidence_intervals."
            f"{reporter.image_format}"
        )
    )


def test_plot_p_value_heatmap_creates_file(
    comparison_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    reporter = StatisticalComparisonReporter(
        input_path=(
            tmp_path
            / "unused.csv"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    output_path = (
        reporter.plot_p_value_heatmap(
            results=(
                comparison_dataframe
            ),
            comparison_type="feature_set",
            metric="f1",
        )
    )

    assert output_path.exists()

    assert (
        output_path.name
        == (
            "feature_set_f1_p_value_heatmap."
            f"{reporter.image_format}"
        )
    )


def test_run_generates_all_expected_outputs(
    comparison_input_path: Path,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "reporter"
    )

    reporter = StatisticalComparisonReporter(
        input_path=(
            comparison_input_path
        ),
        output_directory=(
            output_directory
        ),
    )

    outputs = reporter.run()

    expected_keys = {
        "complete_results",
        "summary_table",
        "significance_summary",
        "effect_size_summary",
        "significant_results",
        "markdown_report",
        "model_f1_confidence_plot",
        "feature_f1_confidence_plot",
        "model_f1_p_value_heatmap",
        "feature_f1_p_value_heatmap",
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


def test_markdown_report_contains_scientific_sections(
    comparison_input_path: Path,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "reporter"
    )

    reporter = StatisticalComparisonReporter(
        input_path=(
            comparison_input_path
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
        "# Statistical Comparison Report"
        in markdown
    )

    assert (
        "## Model Comparisons"
        in markdown
    )

    assert (
        "## Feature-Set Comparisons"
        in markdown
    )

    assert (
        "## Statistical Significance Summary"
        in markdown
    )

    assert (
        "## Effect Size Summary"
        in markdown
    )

    assert (
        "Wilcoxon signed-rank"
        in markdown
    )

    assert (
        "bootstrap confidence interval"
        in markdown.lower()
    )

    assert (
        "clinical validity"
        in markdown.lower()
    )