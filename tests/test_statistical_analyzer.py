import numpy as np
import pandas as pd
import pytest

from src.evaluation.statistical_analyzer import (
    StatisticalAnalyzer,
)


@pytest.fixture
def analyzer() -> StatisticalAnalyzer:
    """
    Create a deterministic statistical analyzer.
    """

    return StatisticalAnalyzer(
        confidence_level=0.95,
        bootstrap_iterations=1000,
        random_state=42,
        significance_level=0.05,
    )


def test_initialization_uses_explicit_values() -> None:
    analyzer = StatisticalAnalyzer(
        confidence_level=0.90,
        bootstrap_iterations=500,
        random_state=17,
        significance_level=0.01,
    )

    assert analyzer.confidence_level == 0.90
    assert analyzer.bootstrap_iterations == 500
    assert analyzer.random_state == 17
    assert analyzer.significance_level == 0.01


@pytest.mark.parametrize(
    (
        "confidence_level",
        "expected_message",
    ),
    [
        (
            0.0,
            "confidence_level must be between 0 and 1",
        ),
        (
            1.0,
            "confidence_level must be between 0 and 1",
        ),
        (
            -0.1,
            "confidence_level must be between 0 and 1",
        ),
        (
            1.1,
            "confidence_level must be between 0 and 1",
        ),
    ],
)
def test_invalid_confidence_level_raises_error(
    confidence_level: float,
    expected_message: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        StatisticalAnalyzer(
            confidence_level=confidence_level,
        )


@pytest.mark.parametrize(
    "bootstrap_iterations",
    [
        0,
        -1,
    ],
)
def test_invalid_bootstrap_iterations_raises_error(
    bootstrap_iterations: int,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "bootstrap_iterations must be "
            "at least 1"
        ),
    ):
        StatisticalAnalyzer(
            bootstrap_iterations=(
                bootstrap_iterations
            ),
        )


@pytest.mark.parametrize(
    "significance_level",
    [
        0.0,
        1.0,
        -0.1,
        1.1,
    ],
)
def test_invalid_significance_level_raises_error(
    significance_level: float,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "significance_level must be "
            "between 0 and 1"
        ),
    ):
        StatisticalAnalyzer(
            significance_level=(
                significance_level
            ),
        )


def test_validate_paired_values_rejects_different_lengths(
    analyzer: StatisticalAnalyzer,
) -> None:
    baseline = [
        0.60,
        0.62,
        0.64,
    ]

    comparison = [
        0.70,
        0.72,
    ]

    with pytest.raises(
        ValueError,
        match=(
            "Paired metric arrays must have "
            "the same length"
        ),
    ):
        analyzer.compare(
            baseline_values=baseline,
            comparison_values=comparison,
            metric="f1",
        )


def test_validate_paired_values_requires_two_observations(
    analyzer: StatisticalAnalyzer,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "At least two paired observations "
            "are required"
        ),
    ):
        analyzer.compare(
            baseline_values=[
                0.60,
            ],
            comparison_values=[
                0.70,
            ],
            metric="f1",
        )


def test_validate_paired_values_rejects_missing_values(
    analyzer: StatisticalAnalyzer,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Paired metric arrays contain "
            "missing values"
        ),
    ):
        analyzer.compare(
            baseline_values=[
                0.60,
                np.nan,
                0.62,
            ],
            comparison_values=[
                0.70,
                0.72,
                0.74,
            ],
            metric="f1",
        )


def test_validate_paired_values_rejects_infinite_values(
    analyzer: StatisticalAnalyzer,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Paired metric arrays contain "
            "non-finite values"
        ),
    ):
        analyzer.compare(
            baseline_values=[
                0.60,
                np.inf,
                0.62,
            ],
            comparison_values=[
                0.70,
                0.72,
                0.74,
            ],
            metric="f1",
        )


def test_compare_calculates_paired_differences(
    analyzer: StatisticalAnalyzer,
) -> None:
    baseline = [
        0.60,
        0.62,
        0.64,
        0.66,
        0.68,
    ]

    comparison = [
        0.70,
        0.72,
        0.74,
        0.76,
        0.78,
    ]

    result = analyzer.compare(
        baseline_values=baseline,
        comparison_values=comparison,
        metric="f1",
    )

    assert result[
        "observation_count"
    ] == 5

    assert result[
        "baseline_mean"
    ] == pytest.approx(
        0.64
    )

    assert result[
        "comparison_mean"
    ] == pytest.approx(
        0.74
    )

    assert result[
        "mean_difference"
    ] == pytest.approx(
        0.10
    )

    assert result[
        "median_difference"
    ] == pytest.approx(
        0.10
    )

    assert result[
        "improvement_direction"
    ] == "comparison_better"


def test_compare_reports_baseline_better(
    analyzer: StatisticalAnalyzer,
) -> None:
    result = analyzer.compare(
        baseline_values=[
            0.80,
            0.82,
            0.84,
            0.86,
        ],
        comparison_values=[
            0.70,
            0.72,
            0.74,
            0.76,
        ],
        metric="pr_auc",
    )

    assert result[
        "mean_difference"
    ] < 0

    assert result[
        "improvement_direction"
    ] == "baseline_better"


def test_compare_reports_no_difference_for_equal_values(
    analyzer: StatisticalAnalyzer,
) -> None:
    values = [
        0.70,
        0.72,
        0.74,
        0.76,
    ]

    result = analyzer.compare(
        baseline_values=values,
        comparison_values=values,
        metric="f1",
    )

    assert result[
        "mean_difference"
    ] == pytest.approx(
        0.0
    )

    assert result[
        "median_difference"
    ] == pytest.approx(
        0.0
    )

    assert result[
        "wilcoxon_statistic"
    ] == pytest.approx(
        0.0
    )

    assert result[
        "p_value"
    ] == pytest.approx(
        1.0
    )

    assert result[
        "is_significant"
    ] is False

    assert result[
        "improvement_direction"
    ] == "no_difference"


def test_bootstrap_confidence_interval_is_deterministic(
    analyzer: StatisticalAnalyzer,
) -> None:
    baseline = [
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ]

    comparison = [
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
    ]

    first_result = analyzer.compare(
        baseline_values=baseline,
        comparison_values=comparison,
        metric="f1",
    )

    second_result = analyzer.compare(
        baseline_values=baseline,
        comparison_values=comparison,
        metric="f1",
    )

    assert first_result[
        "confidence_interval_lower"
    ] == pytest.approx(
        second_result[
            "confidence_interval_lower"
        ]
    )

    assert first_result[
        "confidence_interval_upper"
    ] == pytest.approx(
        second_result[
            "confidence_interval_upper"
        ]
    )


def test_confidence_interval_contains_mean_difference(
    analyzer: StatisticalAnalyzer,
) -> None:
    result = analyzer.compare(
        baseline_values=[
            0.50,
            0.52,
            0.54,
            0.56,
            0.58,
            0.60,
        ],
        comparison_values=[
            0.60,
            0.62,
            0.64,
            0.66,
            0.68,
            0.70,
        ],
        metric="f1",
    )

    assert (
        result[
            "confidence_interval_lower"
        ]
        <= result[
            "mean_difference"
        ]
        <= result[
            "confidence_interval_upper"
        ]
    )


def test_compare_calculates_paired_effect_size(
    analyzer: StatisticalAnalyzer,
) -> None:
    result = analyzer.compare(
        baseline_values=[
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
        ],
        comparison_values=[
            0.55,
            0.62,
            0.66,
            0.74,
            0.77,
        ],
        metric="f1",
    )

    assert np.isfinite(
        result[
            "paired_effect_size"
        ]
    )

    assert result[
        "paired_effect_size"
    ] > 0


def test_effect_size_is_zero_when_values_are_equal(
    analyzer: StatisticalAnalyzer,
) -> None:
    values = [
        0.60,
        0.62,
        0.64,
        0.66,
    ]

    result = analyzer.compare(
        baseline_values=values,
        comparison_values=values,
        metric="f1",
    )

    assert result[
        "paired_effect_size"
    ] == pytest.approx(
        0.0
    )

    assert result[
        "effect_size_magnitude"
    ] == "negligible"


@pytest.mark.parametrize(
    (
        "effect_size",
        "expected_magnitude",
    ),
    [
        (
            0.05,
            "negligible",
        ),
        (
            0.25,
            "small",
        ),
        (
            0.55,
            "medium",
        ),
        (
            0.85,
            "large",
        ),
        (
            -0.85,
            "large",
        ),
    ],
)
def test_classify_effect_size(
    effect_size: float,
    expected_magnitude: str,
) -> None:
    assert (
        StatisticalAnalyzer
        .classify_effect_size(
            effect_size
        )
        == expected_magnitude
    )


def test_compare_returns_expected_fields(
    analyzer: StatisticalAnalyzer,
) -> None:
    result = analyzer.compare(
        baseline_values=[
            0.60,
            0.62,
            0.64,
            0.66,
            0.68,
        ],
        comparison_values=[
            0.65,
            0.68,
            0.70,
            0.72,
            0.75,
        ],
        metric="pr_auc",
    )

    expected_fields = {
        "metric",
        "observation_count",
        "baseline_mean",
        "baseline_std",
        "comparison_mean",
        "comparison_std",
        "mean_difference",
        "median_difference",
        "confidence_level",
        "confidence_interval_lower",
        "confidence_interval_upper",
        "wilcoxon_statistic",
        "p_value",
        "significance_level",
        "is_significant",
        "paired_effect_size",
        "effect_size_magnitude",
        "improvement_direction",
    }

    assert set(
        result
    ) == expected_fields


def test_compare_frame_returns_one_row(
    analyzer: StatisticalAnalyzer,
) -> None:
    result = analyzer.compare_frame(
        baseline_values=[
            0.60,
            0.62,
            0.64,
            0.66,
        ],
        comparison_values=[
            0.65,
            0.67,
            0.69,
            0.71,
        ],
        metric="f1",
    )

    assert isinstance(
        result,
        pd.DataFrame,
    )

    assert len(
        result
    ) == 1

    assert result.iloc[
        0
    ][
        "metric"
    ] == "f1"


def test_small_floating_point_differences_are_treated_as_equal(
    analyzer: StatisticalAnalyzer,
) -> None:
    baseline = [
        0.70,
        0.72,
        0.74,
    ]

    comparison = [
        0.70 + 1e-16,
        0.72 + 1e-16,
        0.74 + 1e-16,
    ]

    result = analyzer.compare(
        baseline_values=baseline,
        comparison_values=comparison,
        metric="f1",
    )

    assert result[
        "improvement_direction"
    ] == "no_difference"