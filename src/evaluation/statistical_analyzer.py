from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class StatisticalAnalyzer:
    """
    Perform paired statistical comparisons between experiment
    results.

    The analyzer calculates:

    - descriptive statistics for both paired samples;
    - paired mean and median differences;
    - bootstrap confidence intervals for the mean difference;
    - Wilcoxon signed-rank significance testing;
    - paired standardized effect size;
    - qualitative effect-size magnitude;
    - direction of performance difference.

    The comparison difference is calculated as:

        comparison_values - baseline_values

    Therefore, a positive difference indicates that the comparison
    condition performed better than the baseline condition.
    """

    FLOATING_POINT_TOLERANCE = 1e-12

    def __init__(
        self,
        confidence_level: float = 0.95,
        bootstrap_iterations: int = 10000,
        random_state: int = 42,
        significance_level: float = 0.05,
    ) -> None:
        self.confidence_level = float(
            confidence_level
        )

        self.bootstrap_iterations = int(
            bootstrap_iterations
        )

        self.random_state = int(
            random_state
        )

        self.significance_level = float(
            significance_level
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate statistical-analysis configuration.
        """

        if not (
            0.0
            < self.confidence_level
            < 1.0
        ):
            raise ValueError(
                "confidence_level must be between 0 and 1."
            )

        if self.bootstrap_iterations < 1:
            raise ValueError(
                "bootstrap_iterations must be at least 1."
            )

        if not (
            0.0
            < self.significance_level
            < 1.0
        ):
            raise ValueError(
                "significance_level must be between 0 and 1."
            )

    @staticmethod
    def _to_numeric_array(
        values: Sequence[float] | pd.Series | np.ndarray,
    ) -> np.ndarray:
        """
        Convert an input sequence into a one-dimensional float
        array.
        """

        array = np.asarray(
            values,
            dtype=float,
        )

        if array.ndim != 1:
            raise ValueError(
                "Paired metric arrays must be one-dimensional."
            )

        return array

    def _validate_paired_values(
        self,
        baseline_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
        comparison_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        """
        Validate and normalize paired metric arrays.
        """

        baseline = self._to_numeric_array(
            baseline_values
        )

        comparison = self._to_numeric_array(
            comparison_values
        )

        if len(baseline) != len(comparison):
            raise ValueError(
                "Paired metric arrays must have the same length."
            )

        if len(baseline) < 2:
            raise ValueError(
                "At least two paired observations are required."
            )

        if (
            np.isnan(baseline).any()
            or np.isnan(comparison).any()
        ):
            raise ValueError(
                "Paired metric arrays contain missing values."
            )

        if (
            not np.isfinite(baseline).all()
            or not np.isfinite(comparison).all()
        ):
            raise ValueError(
                "Paired metric arrays contain non-finite values."
            )

        return (
            baseline,
            comparison,
        )

    def _bootstrap_confidence_interval(
        self,
        differences: np.ndarray,
    ) -> tuple[
        float,
        float,
    ]:
        """
        Calculate a percentile bootstrap confidence interval for
        the paired mean difference.

        A new random generator is initialized for every call so
        repeated calls with identical inputs remain deterministic.
        """

        random_generator = (
            np.random.default_rng(
                self.random_state
            )
        )

        observation_count = len(
            differences
        )

        bootstrap_means = np.empty(
            self.bootstrap_iterations,
            dtype=float,
        )

        for iteration in range(
            self.bootstrap_iterations
        ):
            sampled_indices = (
                random_generator.integers(
                    low=0,
                    high=observation_count,
                    size=observation_count,
                )
            )

            bootstrap_sample = differences[
                sampled_indices
            ]

            bootstrap_means[
                iteration
            ] = float(
                np.mean(
                    bootstrap_sample
                )
            )

        alpha = (
            1.0
            - self.confidence_level
        )

        lower_percentile = (
            alpha
            / 2.0
            * 100.0
        )

        upper_percentile = (
            (
                1.0
                - alpha
                / 2.0
            )
            * 100.0
        )

        lower_bound = float(
            np.percentile(
                bootstrap_means,
                lower_percentile,
            )
        )

        upper_bound = float(
            np.percentile(
                bootstrap_means,
                upper_percentile,
            )
        )

        return (
            lower_bound,
            upper_bound,
        )

    def _wilcoxon_test(
        self,
        differences: np.ndarray,
    ) -> tuple[
        float,
        float,
    ]:
        """
        Run a two-sided Wilcoxon signed-rank test.

        SciPy cannot calculate the conventional Wilcoxon statistic
        when every paired difference is zero. That valid edge case
        is represented explicitly as statistic 0 and p-value 1.
        """

        if np.allclose(
            differences,
            0.0,
            atol=self.FLOATING_POINT_TOLERANCE,
            rtol=0.0,
        ):
            return (
                0.0,
                1.0,
            )

        statistic, p_value = wilcoxon(
            differences,
            alternative="two-sided",
            zero_method="wilcox",
        )

        return (
            float(statistic),
            float(p_value),
        )

    def _paired_effect_size(
        self,
        differences: np.ndarray,
    ) -> float:
        """
        Calculate Cohen's dz for paired observations.

        Cohen's dz is the mean paired difference divided by the
        sample standard deviation of the paired differences.
        """

        mean_difference = float(
            np.mean(
                differences
            )
        )

        standard_deviation = float(
            np.std(
                differences,
                ddof=1,
            )
        )

        if abs(
            standard_deviation
        ) <= self.FLOATING_POINT_TOLERANCE:
            if abs(
                mean_difference
            ) <= self.FLOATING_POINT_TOLERANCE:
                return 0.0

            return float(
                np.sign(
                    mean_difference
                )
                * np.inf
            )

        return float(
            mean_difference
            / standard_deviation
        )

    @staticmethod
    def classify_effect_size(
        effect_size: float,
    ) -> str:
        """
        Classify the absolute paired effect size.

        Thresholds follow the conventional Cohen interpretation:

        - below 0.20: negligible
        - 0.20 to below 0.50: small
        - 0.50 to below 0.80: medium
        - 0.80 or above: large
        """

        magnitude = abs(
            float(
                effect_size
            )
        )

        if magnitude < 0.20:
            return "negligible"

        if magnitude < 0.50:
            return "small"

        if magnitude < 0.80:
            return "medium"

        return "large"

    def _improvement_direction(
        self,
        mean_difference: float,
    ) -> str:
        """
        Describe which paired condition performed better.
        """

        if abs(
            mean_difference
        ) <= self.FLOATING_POINT_TOLERANCE:
            return "no_difference"

        if mean_difference > 0.0:
            return "comparison_better"

        return "baseline_better"

    def compare(
        self,
        baseline_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
        comparison_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
        metric: str,
    ) -> dict[str, Any]:
        """
        Compare two paired metric-value sequences.

        Parameters
        ----------
        baseline_values:
            Metric observations from the baseline condition.

        comparison_values:
            Metric observations from the comparison condition.
            Values must correspond positionally to baseline values.

        metric:
            Name of the metric being compared.

        Returns
        -------
        dict[str, Any]
            Statistical comparison results.
        """

        baseline, comparison = (
            self._validate_paired_values(
                baseline_values=baseline_values,
                comparison_values=(
                    comparison_values
                ),
            )
        )

        normalized_metric = str(
            metric
        ).strip().lower()

        if not normalized_metric:
            raise ValueError(
                "metric cannot be empty."
            )

        differences = (
            comparison
            - baseline
        )

        small_differences = np.isclose(
            differences,
            0.0,
            atol=self.FLOATING_POINT_TOLERANCE,
            rtol=0.0,
        )

        differences = differences.copy()

        differences[
            small_differences
        ] = 0.0

        baseline_mean = float(
            np.mean(
                baseline
            )
        )

        baseline_std = float(
            np.std(
                baseline,
                ddof=1,
            )
        )

        comparison_mean = float(
            np.mean(
                comparison
            )
        )

        comparison_std = float(
            np.std(
                comparison,
                ddof=1,
            )
        )

        mean_difference = float(
            np.mean(
                differences
            )
        )

        median_difference = float(
            np.median(
                differences
            )
        )

        (
            confidence_interval_lower,
            confidence_interval_upper,
        ) = self._bootstrap_confidence_interval(
            differences
        )

        (
            wilcoxon_statistic,
            p_value,
        ) = self._wilcoxon_test(
            differences
        )

        paired_effect_size = (
            self._paired_effect_size(
                differences
            )
        )

        effect_size_magnitude = (
            self.classify_effect_size(
                paired_effect_size
            )
        )

        improvement_direction = (
            self._improvement_direction(
                mean_difference
            )
        )

        is_significant = bool(
            p_value
            < self.significance_level
        )

        result: dict[str, Any] = {
            "metric": normalized_metric,
            "observation_count": int(
                len(
                    baseline
                )
            ),
            "baseline_mean": baseline_mean,
            "baseline_std": baseline_std,
            "comparison_mean": comparison_mean,
            "comparison_std": comparison_std,
            "mean_difference": mean_difference,
            "median_difference": (
                median_difference
            ),
            "confidence_level": (
                self.confidence_level
            ),
            "confidence_interval_lower": (
                confidence_interval_lower
            ),
            "confidence_interval_upper": (
                confidence_interval_upper
            ),
            "wilcoxon_statistic": (
                wilcoxon_statistic
            ),
            "p_value": p_value,
            "significance_level": (
                self.significance_level
            ),
            "is_significant": (
                is_significant
            ),
            "paired_effect_size": (
                paired_effect_size
            ),
            "effect_size_magnitude": (
                effect_size_magnitude
            ),
            "improvement_direction": (
                improvement_direction
            ),
        }

        logger.debug(
            "Statistical comparison completed: "
            "metric=%s, observations=%d, "
            "mean_difference=%.6f, p_value=%.6f",
            normalized_metric,
            len(baseline),
            mean_difference,
            p_value,
        )

        return result

    def compare_frame(
        self,
        baseline_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
        comparison_values: (
            Sequence[float]
            | pd.Series
            | np.ndarray
        ),
        metric: str,
    ) -> pd.DataFrame:
        """
        Return a paired statistical comparison as a one-row
        DataFrame.
        """

        result = self.compare(
            baseline_values=baseline_values,
            comparison_values=comparison_values,
            metric=metric,
        )

        return pd.DataFrame(
            [
                result,
            ]
        )