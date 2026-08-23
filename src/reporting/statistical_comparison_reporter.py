from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class StatisticalComparisonReporter:
    """
    Generate dissertation-ready reports from paired statistical
    comparison results.

    Expected input:

        statistical_comparisons.csv

    Generated outputs include:

        complete statistical results
        compact dissertation summary
        significance summary
        effect-size summary
        significant-result table
        Markdown report
        confidence-interval plots
        p-value heatmaps
    """

    REQUIRED_COLUMNS = {
        "comparison_type",
        "dataset_key",
        "dataset_name",
        "feature_set",
        "model_name",
        "baseline_name",
        "comparison_name",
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

    VALID_COMPARISON_TYPES = {
        "model",
        "feature_set",
    }

    VALID_METRICS = {
        "f1",
        "roc_auc",
        "pr_auc",
    }

    VALID_EFFECT_SIZE_MAGNITUDES = {
        "negligible",
        "small",
        "medium",
        "large",
    }

    VALID_IMPROVEMENT_DIRECTIONS = {
        "comparison_better",
        "baseline_better",
        "no_difference",
    }

    FLOATING_POINT_TOLERANCE = 1e-12

    def __init__(
        self,
        input_path: str | Path | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        configured_input = (
            input_path
            if input_path is not None
            else Config.get(
                "statistical_comparison.results_path",
                (
                    "data/reports/statistical_comparison/"
                    "statistical_comparisons.csv"
                ),
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                (
                    "statistical_comparison.reporter."
                    "output_directory"
                ),
                (
                    "data/reports/statistical_comparison/"
                    "reporter"
                ),
            )
        )

        self.input_path = Path(
            configured_input
        )

        self.output_directory = Path(
            configured_output
        )

        self.image_format = str(
            Config.get(
                (
                    "statistical_comparison.reporter."
                    "image_format"
                ),
                "png",
            )
        ).lower()

        self.dpi = int(
            Config.get(
                "statistical_comparison.reporter.dpi",
                300,
            )
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate reporter configuration.
        """

        if self.image_format not in {
            "png",
            "pdf",
            "svg",
        }:
            raise ValueError(
                "Unsupported statistical-comparison "
                f"image format: '{self.image_format}'."
            )

        if self.dpi < 1:
            raise ValueError(
                "Statistical-comparison reporter DPI "
                "must be at least 1."
            )

    @staticmethod
    def _parse_boolean_series(
        series: pd.Series,
    ) -> pd.Series:
        """
        Convert common CSV boolean representations into bool.
        """

        if pd.api.types.is_bool_dtype(
            series
        ):
            return series.astype(bool)

        normalized = (
            series.astype(str)
            .str.strip()
            .str.lower()
        )

        valid_values = {
            "true",
            "false",
            "1",
            "0",
        }

        invalid_values = (
            set(
                normalized.tolist()
            )
            - valid_values
        )

        if invalid_values:
            raise ValueError(
                "Unsupported is_significant values: "
                f"{sorted(invalid_values)}"
            )

        return normalized.map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
            }
        ).astype(bool)

    def load_results(
        self,
    ) -> pd.DataFrame:
        """
        Load and validate statistical comparison results.
        """

        if not self.input_path.exists():
            raise FileNotFoundError(
                "Statistical-comparison result file "
                f"was not found: {self.input_path}"
            )

        try:
            results = pd.read_csv(
                self.input_path
            )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "Statistical-comparison result file "
                "is empty."
            ) from exc

        if results.empty:
            raise ValueError(
                "Statistical-comparison result file "
                "is empty."
            )

        missing_columns = (
            self.REQUIRED_COLUMNS
            - set(results.columns)
        )

        if missing_columns:
            raise ValueError(
                "Statistical-comparison result file "
                "is missing columns: "
                f"{sorted(missing_columns)}"
            )

        validated = results.copy()

        validated[
            "comparison_type"
        ] = (
            validated["comparison_type"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid_comparison_types = (
            set(
                validated[
                    "comparison_type"
                ].tolist()
            )
            - self.VALID_COMPARISON_TYPES
        )

        if invalid_comparison_types:
            raise ValueError(
                "Unsupported statistical-comparison "
                f"types: {sorted(invalid_comparison_types)}"
            )

        validated["metric"] = (
            validated["metric"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid_metrics = (
            set(
                validated[
                    "metric"
                ].tolist()
            )
            - self.VALID_METRICS
        )

        if invalid_metrics:
            raise ValueError(
                "Unsupported statistical-comparison "
                f"metrics: {sorted(invalid_metrics)}"
            )

        validated[
            "effect_size_magnitude"
        ] = (
            validated[
                "effect_size_magnitude"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid_magnitudes = (
            set(
                validated[
                    "effect_size_magnitude"
                ].tolist()
            )
            - self.VALID_EFFECT_SIZE_MAGNITUDES
        )

        if invalid_magnitudes:
            raise ValueError(
                "Unsupported effect-size magnitude "
                f"values: {sorted(invalid_magnitudes)}"
            )

        validated[
            "improvement_direction"
        ] = (
            validated[
                "improvement_direction"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        invalid_directions = (
            set(
                validated[
                    "improvement_direction"
                ].tolist()
            )
            - self.VALID_IMPROVEMENT_DIRECTIONS
        )

        if invalid_directions:
            raise ValueError(
                "Unsupported improvement_direction "
                f"values: {sorted(invalid_directions)}"
            )

        validated[
            "is_significant"
        ] = self._parse_boolean_series(
            validated[
                "is_significant"
            ]
        )

        duplicate_rows = validated.duplicated(
            subset=[
                "comparison_type",
                "dataset_key",
                "feature_set",
                "model_name",
                "baseline_name",
                "comparison_name",
                "metric",
            ],
            keep=False,
        )

        if duplicate_rows.any():
            raise ValueError(
                "Duplicate statistical-comparison "
                "rows were found:\n"
                f"{validated.loc[duplicate_rows].to_string(index=False)}"
            )

        numeric_columns = [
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
            "paired_effect_size",
        ]

        for column in numeric_columns:
            validated[column] = pd.to_numeric(
                validated[column],
                errors="raise",
            )

        if validated[
            numeric_columns
        ].isna().any().any():
            raise ValueError(
                "Statistical-comparison numeric values "
                "contain missing values."
            )

        bounded_columns = [
            "baseline_mean",
            "comparison_mean",
            "baseline_std",
            "comparison_std",
            "confidence_level",
            "p_value",
            "significance_level",
        ]

        tolerance = (
            self.FLOATING_POINT_TOLERANCE
        )

        invalid_bounded = validated[
            (
                validated[
                    bounded_columns
                ]
                < -tolerance
            ).any(
                axis=1
            )
            | (
                validated[
                    bounded_columns
                ]
                > (
                    1.0
                    + tolerance
                )
            ).any(
                axis=1
            )
        ]

        if not invalid_bounded.empty:
            raise ValueError(
                "Statistical-comparison bounded values "
                "are outside their valid ranges."
            )

        validated[
            bounded_columns
        ] = validated[
            bounded_columns
        ].clip(
            lower=0.0,
            upper=1.0,
        )

        if (
            validated[
                "observation_count"
            ]
            < 2
        ).any():
            raise ValueError(
                "Statistical-comparison observation_count "
                "must be at least 2."
            )

        invalid_confidence_ranges = validated[
            validated[
                "confidence_interval_lower"
            ]
            > (
                validated[
                    "confidence_interval_upper"
                ]
                + tolerance
            )
        ]

        if not invalid_confidence_ranges.empty:
            raise ValueError(
                "Statistical-comparison confidence interval "
                "lower bound exceeds upper bound."
            )

        return (
            validated.sort_values(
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
            )
            .reset_index(
                drop=True
            )
        )

    @staticmethod
    def create_summary_table(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create a compact dissertation-ready statistical table.
        """

        columns = [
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

        summary = results[
            columns
        ].copy()

        decimal_columns = [
            "baseline_mean",
            "comparison_mean",
            "mean_difference",
            "confidence_interval_lower",
            "confidence_interval_upper",
            "p_value",
            "paired_effect_size",
        ]

        summary[
            decimal_columns
        ] = summary[
            decimal_columns
        ].round(
            6
        )

        return summary

    @staticmethod
    def create_significance_summary(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Summarize statistically significant results by comparison
        type and metric.
        """

        working = results.copy()

        working[
            "significant_integer"
        ] = (
            working[
                "is_significant"
            ]
            .astype(bool)
            .astype(int)
        )

        summary = (
            working.groupby(
                [
                    "comparison_type",
                    "metric",
                ],
                as_index=False,
            )
            .agg(
                comparison_count=(
                    "metric",
                    "size",
                ),
                significant_count=(
                    "significant_integer",
                    "sum",
                ),
            )
        )

        summary[
            "significant_count"
        ] = summary[
            "significant_count"
        ].astype(int)

        summary[
            "not_significant_count"
        ] = (
            summary[
                "comparison_count"
            ]
            - summary[
                "significant_count"
            ]
        )

        summary[
            "significant_rate"
        ] = (
            summary[
                "significant_count"
            ]
            / summary[
                "comparison_count"
            ]
        )

        summary[
            "significant_rate_percent"
        ] = (
            summary[
                "significant_rate"
            ]
            * 100.0
        )

        summary[
            [
                "significant_rate",
                "significant_rate_percent",
            ]
        ] = summary[
            [
                "significant_rate",
                "significant_rate_percent",
            ]
        ].round(
            6
        )

        return (
            summary[
                [
                    "comparison_type",
                    "metric",
                    "comparison_count",
                    "significant_count",
                    "not_significant_count",
                    "significant_rate",
                    "significant_rate_percent",
                ]
            ]
            .sort_values(
                [
                    "comparison_type",
                    "metric",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    @staticmethod
    def create_effect_size_summary(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Summarize effect-size magnitude frequencies.
        """

        working = results.copy()

        working[
            "absolute_effect_size"
        ] = working[
            "paired_effect_size"
        ].abs()

        summary = (
            working.groupby(
                [
                    "comparison_type",
                    "metric",
                    "effect_size_magnitude",
                ],
                as_index=False,
            )
            .agg(
                comparison_count=(
                    "metric",
                    "size",
                ),
                mean_absolute_effect_size=(
                    "absolute_effect_size",
                    "mean",
                ),
            )
        )

        summary[
            "mean_absolute_effect_size"
        ] = summary[
            "mean_absolute_effect_size"
        ].round(
            6
        )

        magnitude_order = {
            "negligible": 0,
            "small": 1,
            "medium": 2,
            "large": 3,
        }

        summary[
            "_magnitude_order"
        ] = summary[
            "effect_size_magnitude"
        ].map(
            magnitude_order
        )

        return (
            summary.sort_values(
                [
                    "comparison_type",
                    "metric",
                    "_magnitude_order",
                ]
            )
            .drop(
                columns=[
                    "_magnitude_order",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    @staticmethod
    def create_significant_results(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Return only statistically significant comparisons.
        """

        significant = results[
            results[
                "is_significant"
            ].astype(bool)
        ].copy()

        return (
            significant.sort_values(
                [
                    "p_value",
                    "comparison_type",
                    "dataset_name",
                    "metric",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    @staticmethod
    def _comparison_label(
        row: pd.Series,
    ) -> str:
        """
        Create a readable plot label for one comparison.
        """

        comparison = (
            f"{row['baseline_name']} → "
            f"{row['comparison_name']}"
        )

        if (
            row["comparison_type"]
            == "model"
        ):
            context = str(
                row["feature_set"]
            ).title()
        else:
            context = str(
                row["model_name"]
            )

        return (
            f"{row['dataset_name']}\n"
            f"{context}\n"
            f"{comparison}"
        )

    def plot_confidence_intervals(
        self,
        results: pd.DataFrame,
        comparison_type: str,
        metric: str,
    ) -> Path:
        """
        Plot paired mean differences with bootstrap confidence
        intervals.
        """

        normalized_type = str(
            comparison_type
        ).strip().lower()

        normalized_metric = str(
            metric
        ).strip().lower()

        subset = results[
            (
                results[
                    "comparison_type"
                ]
                == normalized_type
            )
            & (
                results["metric"]
                == normalized_metric
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                "No statistical-comparison rows were found "
                f"for comparison_type='{normalized_type}' "
                f"and metric='{normalized_metric}'."
            )

        subset[
            "plot_label"
        ] = subset.apply(
            self._comparison_label,
            axis=1,
        )

        subset = subset.sort_values(
            "mean_difference",
            ascending=True,
        ).reset_index(
            drop=True
        )

        lower_errors = (
            subset[
                "mean_difference"
            ]
            - subset[
                "confidence_interval_lower"
            ]
        )

        upper_errors = (
            subset[
                "confidence_interval_upper"
            ]
            - subset[
                "mean_difference"
            ]
        )

        error_values = np.vstack(
            [
                lower_errors.to_numpy(
                    dtype=float
                ),
                upper_errors.to_numpy(
                    dtype=float
                ),
            ]
        )

        figure_height = max(
            6.0,
            0.65
            * len(
                subset
            ),
        )

        figure, axis = plt.subplots(
            figsize=(
                11,
                figure_height,
            )
        )

        positions = np.arange(
            len(
                subset
            )
        )

        axis.errorbar(
            subset[
                "mean_difference"
            ],
            positions,
            xerr=error_values,
            fmt="o",
            capsize=4,
        )

        axis.axvline(
            0.0,
            linewidth=1,
        )

        axis.set_yticks(
            positions
        )

        axis.set_yticklabels(
            subset[
                "plot_label"
            ]
        )

        axis.set_xlabel(
            (
                "Mean paired difference "
                "(comparison − baseline)"
            )
        )

        axis.set_ylabel(
            "Experiment comparison"
        )

        axis.set_title(
            (
                f"{normalized_type.replace('_', ' ').title()} "
                f"{normalized_metric.upper()} "
                "Bootstrap Confidence Intervals"
            )
        )

        axis.grid(
            axis="x",
            alpha=0.3,
        )

        figure.tight_layout()

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            self.output_directory
            / (
                f"{normalized_type}_"
                f"{normalized_metric}_"
                "confidence_intervals."
                f"{self.image_format}"
            )
        )

        figure.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

        return output_path

    def plot_p_value_heatmap(
        self,
        results: pd.DataFrame,
        comparison_type: str,
        metric: str,
    ) -> Path:
        """
        Plot a heatmap of Wilcoxon p-values.
        """

        normalized_type = str(
            comparison_type
        ).strip().lower()

        normalized_metric = str(
            metric
        ).strip().lower()

        subset = results[
            (
                results[
                    "comparison_type"
                ]
                == normalized_type
            )
            & (
                results["metric"]
                == normalized_metric
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                "No statistical-comparison rows were found "
                f"for comparison_type='{normalized_type}' "
                f"and metric='{normalized_metric}'."
            )

        subset[
            "comparison_label"
        ] = (
            subset[
                "baseline_name"
            ].astype(str)
            + " → "
            + subset[
                "comparison_name"
            ].astype(str)
        )

        if normalized_type == "model":
            subset[
                "context_label"
            ] = subset[
                "feature_set"
            ].astype(str).str.title()
        else:
            subset[
                "context_label"
            ] = subset[
                "model_name"
            ].astype(str)

        matrix_source = subset.copy()

        duplicate_cells = (
            matrix_source.duplicated(
                subset=[
                    "dataset_name",
                    "context_label",
                    "comparison_label",
                ],
                keep=False,
            )
        )

        if duplicate_cells.any():
            raise ValueError(
                "P-value heatmap requires one row per "
                "dataset, context and comparison."
            )

        matrix_source[
            "column_label"
        ] = (
            matrix_source[
                "context_label"
            ]
            + "\n"
            + matrix_source[
                "comparison_label"
            ]
        )

        matrix = (
            matrix_source.pivot(
                index="dataset_name",
                columns="column_label",
                values="p_value",
            )
            .sort_index()
        )

        masked_values = np.ma.masked_invalid(
            matrix.to_numpy(
                dtype=float
            )
        )

        figure_width = max(
            9.0,
            1.3
            * len(
                matrix.columns
            ),
        )

        figure, axis = plt.subplots(
            figsize=(
                figure_width,
                6,
            )
        )

        image = axis.imshow(
            masked_values,
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
        )

        axis.set_xticks(
            range(
                len(
                    matrix.columns
                )
            )
        )

        axis.set_xticklabels(
            matrix.columns,
            rotation=40,
            ha="right",
        )

        axis.set_yticks(
            range(
                len(
                    matrix.index
                )
            )
        )

        axis.set_yticklabels(
            matrix.index
        )

        axis.set_xlabel(
            "Experiment comparison"
        )

        axis.set_ylabel(
            "Dataset"
        )

        axis.set_title(
            (
                f"{normalized_type.replace('_', ' ').title()} "
                f"{normalized_metric.upper()} "
                "Wilcoxon p-values"
            )
        )

        for row_index in range(
            matrix.shape[0]
        ):
            for column_index in range(
                matrix.shape[1]
            ):
                value = matrix.iloc[
                    row_index,
                    column_index,
                ]

                label = (
                    "—"
                    if pd.isna(
                        value
                    )
                    else f"{value:.3f}"
                )

                axis.text(
                    column_index,
                    row_index,
                    label,
                    ha="center",
                    va="center",
                )

        colorbar = figure.colorbar(
            image,
            ax=axis,
        )

        colorbar.set_label(
            "p-value"
        )

        figure.tight_layout()

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            self.output_directory
            / (
                f"{normalized_type}_"
                f"{normalized_metric}_"
                "p_value_heatmap."
                f"{self.image_format}"
            )
        )

        figure.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
        )

        plt.close(
            figure
        )

        return output_path

    @staticmethod
    def _markdown_table(
        dataframe: pd.DataFrame,
    ) -> str:
        """
        Convert a DataFrame into Markdown.
        """

        if dataframe.empty:
            return (
                "_No matching results were available._"
            )

        return dataframe.to_markdown(
            index=False
        )

    def save_markdown_report(
        self,
        results: pd.DataFrame,
        summary_table: pd.DataFrame,
        significance_summary: pd.DataFrame,
        effect_size_summary: pd.DataFrame,
        significant_results: pd.DataFrame,
        output_path: Path,
    ) -> None:
        """
        Save a consolidated dissertation-ready Markdown report.
        """

        model_results = summary_table[
            summary_table[
                "comparison_type"
            ]
            == "model"
        ]

        feature_results = summary_table[
            summary_table[
                "comparison_type"
            ]
            == "feature_set"
        ]

        markdown = "\n".join(
            [
                "# Statistical Comparison Report",
                "",
                (
                    "This report presents paired statistical "
                    "comparisons across repeated cross-validation "
                    "folds."
                ),
                "",
                "## Methodology",
                "",
                (
                    "The Wilcoxon signed-rank test was used to "
                    "compare paired fold-level observations. "
                    "Uncertainty in the paired mean difference "
                    "was estimated using a percentile bootstrap "
                    "confidence interval. Paired Cohen's dz was "
                    "used as the standardized effect size."
                ),
                "",
                "## Model Comparisons",
                "",
                self._markdown_table(
                    model_results
                ),
                "",
                "## Feature-Set Comparisons",
                "",
                self._markdown_table(
                    feature_results
                ),
                "",
                "## Statistical Significance Summary",
                "",
                self._markdown_table(
                    significance_summary
                ),
                "",
                "## Effect Size Summary",
                "",
                self._markdown_table(
                    effect_size_summary
                ),
                "",
                "## Statistically Significant Results",
                "",
                self._markdown_table(
                    significant_results
                ),
                "",
                "## Scientific Interpretation",
                "",
                (
                    "A statistically significant result indicates "
                    "that the paired fold-level performance "
                    "difference is unlikely to be explained solely "
                    "by random fold variation under the selected "
                    "significance threshold. Statistical "
                    "significance should be interpreted together "
                    "with the confidence interval, effect size and "
                    "the practical magnitude of the observed "
                    "difference."
                ),
                "",
                (
                    "These comparisons evaluate models against "
                    "synthetic intervention labels generated from "
                    "engineered emotion-drift features. Therefore, "
                    "the results describe reproducibility of the "
                    "synthetic labeling framework and do not "
                    "establish clinical validity or clinical "
                    "effectiveness."
                ),
                "",
                (
                    f"The report contains {len(results)} total "
                    "statistical comparisons, of which "
                    f"{len(significant_results)} were statistically "
                    "significant."
                ),
                "",
            ]
        )

        output_path.write_text(
            markdown,
            encoding="utf-8",
        )

    def save_reports(
        self,
        results: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Generate and save every statistical comparison report.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_table = (
            self.create_summary_table(
                results
            )
        )

        significance_summary = (
            self.create_significance_summary(
                results
            )
        )

        effect_size_summary = (
            self.create_effect_size_summary(
                results
            )
        )

        significant_results = (
            self.create_significant_results(
                results
            )
        )

        complete_path = (
            self.output_directory
            / "statistical_comparisons_complete.csv"
        )

        summary_path = (
            self.output_directory
            / "statistical_comparison_summary.csv"
        )

        significance_path = (
            self.output_directory
            / "statistical_significance_summary.csv"
        )

        effect_size_path = (
            self.output_directory
            / "statistical_effect_size_summary.csv"
        )

        significant_results_path = (
            self.output_directory
            / "statistically_significant_results.csv"
        )

        markdown_path = (
            self.output_directory
            / "statistical_comparison_report.md"
        )

        results.to_csv(
            complete_path,
            index=False,
        )

        summary_table.to_csv(
            summary_path,
            index=False,
        )

        significance_summary.to_csv(
            significance_path,
            index=False,
        )

        effect_size_summary.to_csv(
            effect_size_path,
            index=False,
        )

        significant_results.to_csv(
            significant_results_path,
            index=False,
        )

        self.save_markdown_report(
            results=results,
            summary_table=summary_table,
            significance_summary=(
                significance_summary
            ),
            effect_size_summary=(
                effect_size_summary
            ),
            significant_results=(
                significant_results
            ),
            output_path=markdown_path,
        )

        model_f1_confidence_plot = (
            self.plot_confidence_intervals(
                results=results,
                comparison_type="model",
                metric="f1",
            )
        )

        feature_f1_confidence_plot = (
            self.plot_confidence_intervals(
                results=results,
                comparison_type="feature_set",
                metric="f1",
            )
        )

        model_f1_p_value_heatmap = (
            self.plot_p_value_heatmap(
                results=results,
                comparison_type="model",
                metric="f1",
            )
        )

        feature_f1_p_value_heatmap = (
            self.plot_p_value_heatmap(
                results=results,
                comparison_type="feature_set",
                metric="f1",
            )
        )

        logger.info(
            "Saved statistical-comparison reports to: %s",
            self.output_directory,
        )

        return {
            "complete_results": complete_path,
            "summary_table": summary_path,
            "significance_summary": (
                significance_path
            ),
            "effect_size_summary": (
                effect_size_path
            ),
            "significant_results": (
                significant_results_path
            ),
            "markdown_report": (
                markdown_path
            ),
            "model_f1_confidence_plot": (
                model_f1_confidence_plot
            ),
            "feature_f1_confidence_plot": (
                feature_f1_confidence_plot
            ),
            "model_f1_p_value_heatmap": (
                model_f1_p_value_heatmap
            ),
            "feature_f1_p_value_heatmap": (
                feature_f1_p_value_heatmap
            ),
        }

    def run(
        self,
    ) -> dict[str, Path]:
        """
        Load results and generate all statistical reports.
        """

        logger.info("=" * 70)
        logger.info(
            "Statistical Comparison Reporter Started"
        )
        logger.info("=" * 70)

        results = self.load_results()

        logger.info(
            "Loaded %d statistical comparison rows.",
            len(
                results
            ),
        )

        generated_files = (
            self.save_reports(
                results
            )
        )

        logger.info("=" * 70)
        logger.info(
            "Statistical Comparison Reporter Finished"
        )
        logger.info("=" * 70)

        return generated_files