from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class LabelSensitivityReporter:
    """
    Generate dissertation-ready reports from label-sensitivity
    analysis outputs.

    Expected input files:

        label_distribution.csv
        label_sensitivity_summary.csv

    Generated outputs:

        label_sensitivity_complete.csv
        label_distribution_summary.csv
        label_f1_comparison.csv
        label_pr_auc_comparison.csv
        label_sensitivity_report.md
        label_positive_rate_comparison.png
        label_f1_comparison.png
        label_pr_auc_comparison.png

    Scenarios that were skipped during cross-validation remain in
    the distribution report, but are not fabricated in metric
    comparison tables.
    """

    DISTRIBUTION_FILENAME = (
        "label_distribution.csv"
    )

    SUMMARY_FILENAME = (
        "label_sensitivity_summary.csv"
    )

    SCENARIO_ORDER = {
        "conservative": 0,
        "baseline": 1,
        "moderate": 2,
        "liberal": 3,
    }

    VALID_CV_STATUSES = {
        "completed",
        "skipped",
    }

    VALID_COMPARISON_METRICS = {
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    }

    REQUIRED_DISTRIBUTION_COLUMNS = {
        "dataset_key",
        "dataset_name",
        "scenario_key",
        "scenario_name",
        "drift_threshold",
        "flow_variability_threshold",
        "coping_threshold",
        "distress_threshold",
        "total_samples",
        "positive_samples",
        "negative_samples",
        "positive_rate",
        "cv_status",
        "cv_skip_reason",
    }

    REQUIRED_SUMMARY_COLUMNS = {
        "dataset_key",
        "dataset_name",
        "scenario_key",
        "scenario_name",
        "feature_set",
        "model_name",
        "n_folds",
        "metric",
        "mean",
        "std",
        "min",
        "max",
    }

    def __init__(
        self,
        input_directory: str | Path | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        configured_input = (
            input_directory
            if input_directory is not None
            else Config.get(
                "label_sensitivity.output_directory",
                "data/reports/label_sensitivity",
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                (
                    "label_sensitivity.reporter."
                    "output_directory"
                ),
                (
                    "data/reports/label_sensitivity/"
                    "reporter"
                ),
            )
        )

        self.input_directory = Path(
            configured_input
        )

        self.output_directory = Path(
            configured_output
        )

        self.image_format = str(
            Config.get(
                (
                    "label_sensitivity.reporter."
                    "image_format"
                ),
                "png",
            )
        ).lower()

        self.dpi = int(
            Config.get(
                "label_sensitivity.reporter.dpi",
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
                "Unsupported label-sensitivity image format: "
                f"'{self.image_format}'."
            )

        if self.dpi < 1:
            raise ValueError(
                "Label-sensitivity reporter DPI must be "
                "at least 1."
            )

    @property
    def distribution_path(
        self,
    ) -> Path:
        return (
            self.input_directory
            / self.DISTRIBUTION_FILENAME
        )

    @property
    def summary_path(
        self,
    ) -> Path:
        return (
            self.input_directory
            / self.SUMMARY_FILENAME
        )

    @classmethod
    def _scenario_sort_value(
        cls,
        scenario_key: object,
    ) -> int:
        """
        Return the scientific ordering for a scenario.

        Unknown scenarios are placed after the four standard
        scenarios while still being retained.
        """

        normalized = str(
            scenario_key
        ).strip().lower()

        return cls.SCENARIO_ORDER.get(
            normalized,
            len(cls.SCENARIO_ORDER),
        )

    @classmethod
    def _sort_by_scenario(
        cls,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Sort rows using the configured scientific scenario order.
        """

        sorted_frame = dataframe.copy()

        sorted_frame[
            "_scenario_order"
        ] = sorted_frame[
            "scenario_key"
        ].map(
            cls._scenario_sort_value
        )

        sort_columns = [
            "dataset_name",
            "_scenario_order",
            "scenario_name",
        ]

        if "metric" in sorted_frame.columns:
            sort_columns.append(
                "metric"
            )

        sorted_frame = (
            sorted_frame.sort_values(
                sort_columns
            )
            .drop(
                columns=[
                    "_scenario_order",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        return sorted_frame

    @staticmethod
    def _read_csv(
        path: Path,
        empty_message: str,
    ) -> pd.DataFrame:
        """
        Read one CSV and convert empty-file errors into a clear
        validation error.
        """

        try:
            dataframe = pd.read_csv(
                path
            )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                empty_message
            ) from exc

        if dataframe.empty:
            raise ValueError(
                empty_message
            )

        return dataframe

    def _validate_distribution(
        self,
        distribution: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Validate label-distribution data.
        """

        missing_columns = (
            self.REQUIRED_DISTRIBUTION_COLUMNS
            - set(distribution.columns)
        )

        if missing_columns:
            raise ValueError(
                "Label-distribution file is missing columns: "
                f"{sorted(missing_columns)}"
            )

        duplicate_rows = distribution.duplicated(
            subset=[
                "dataset_key",
                "scenario_key",
            ],
            keep=False,
        )

        if duplicate_rows.any():
            raise ValueError(
                "Duplicate label-distribution rows were found:\n"
                f"{distribution.loc[duplicate_rows].to_string(index=False)}"
            )

        statuses = set(
            distribution[
                "cv_status"
            ]
            .astype(str)
            .str.strip()
            .str.lower()
            .tolist()
        )

        invalid_statuses = (
            statuses
            - self.VALID_CV_STATUSES
        )

        if invalid_statuses:
            raise ValueError(
                "Unsupported cv_status values: "
                f"{sorted(invalid_statuses)}"
            )

        numeric_columns = [
            "drift_threshold",
            "flow_variability_threshold",
            "coping_threshold",
            "distress_threshold",
            "total_samples",
            "positive_samples",
            "negative_samples",
            "positive_rate",
        ]

        validated = distribution.copy()

        for column in numeric_columns:
            validated[column] = pd.to_numeric(
                validated[column],
                errors="raise",
            )

        validated["cv_status"] = (
            validated["cv_status"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        validated[
            "cv_skip_reason"
        ] = validated[
            "cv_skip_reason"
        ].fillna(
            ""
        ).astype(
            str
        )

        invalid_counts = validated[
            (
                validated["total_samples"]
                < 0
            )
            | (
                validated["positive_samples"]
                < 0
            )
            | (
                validated["negative_samples"]
                < 0
            )
        ]

        if not invalid_counts.empty:
            raise ValueError(
                "Label-distribution sample counts cannot "
                "be negative."
            )

        count_mismatch = validated[
            validated["total_samples"]
            != (
                validated["positive_samples"]
                + validated["negative_samples"]
            )
        ]

        if not count_mismatch.empty:
            raise ValueError(
                "Label-distribution totals do not equal "
                "positive plus negative samples."
            )

        invalid_rates = validated[
            (
                validated["positive_rate"]
                < 0.0
            )
            | (
                validated["positive_rate"]
                > 1.0
            )
        ]

        if not invalid_rates.empty:
            raise ValueError(
                "Label-distribution positive_rate must be "
                "between 0 and 1."
            )

        return validated

    def _validate_summary(
        self,
        summary: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Validate repeated cross-validation summary data.
        """

        missing_columns = (
            self.REQUIRED_SUMMARY_COLUMNS
            - set(summary.columns)
        )

        if missing_columns:
            raise ValueError(
                "Label-sensitivity summary file is missing "
                f"columns: {sorted(missing_columns)}"
            )

        duplicate_rows = summary.duplicated(
            subset=[
                "dataset_key",
                "scenario_key",
                "feature_set",
                "model_name",
                "metric",
            ],
            keep=False,
        )

        if duplicate_rows.any():
            raise ValueError(
                "Duplicate label-sensitivity summary rows "
                "were found:\n"
                f"{summary.loc[duplicate_rows].to_string(index=False)}"
            )

        validated = summary.copy()

        validated["metric"] = (
            validated["metric"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        unsupported_metrics = (
            set(
                validated[
                    "metric"
                ].tolist()
            )
            - self.VALID_COMPARISON_METRICS
        )

        if unsupported_metrics:
            raise ValueError(
                "Unsupported label-sensitivity metrics: "
                f"{sorted(unsupported_metrics)}"
            )

        numeric_columns = [
            "n_folds",
            "mean",
            "std",
            "min",
            "max",
        ]

        for column in numeric_columns:
            validated[column] = pd.to_numeric(
                validated[column],
                errors="raise",
            )

        if (
            validated["n_folds"]
            < 1
        ).any():
            raise ValueError(
                "Label-sensitivity n_folds must be at least 1."
            )

        tolerance = 1e-12

        bounded_metric_columns = [
            "mean",
            "min",
            "max",
        ]

        invalid_metric_values = validated[
            (
                validated[
                    bounded_metric_columns
                ]
                < -tolerance
            ).any(
                axis=1
            )
            | (
                validated[
                    bounded_metric_columns
                ]
                > (
                    1.0
                    + tolerance
                )
            ).any(
                axis=1
            )
            | (
                validated["std"]
                < -tolerance
            )
        ]

        if not invalid_metric_values.empty:
            raise ValueError(
                "Label-sensitivity metric values are outside "
                "their valid ranges."
            )

        validated[
            bounded_metric_columns
        ] = validated[
            bounded_metric_columns
        ].clip(
            lower=0.0,
            upper=1.0,
        )

        validated["std"] = (
            validated["std"]
            .clip(
                lower=0.0
            )
        )

        invalid_ranges = validated[
            (
                validated["min"]
                > (
                    validated["mean"]
                    + tolerance
                )
            )
            | (
                validated["mean"]
                > (
                    validated["max"]
                    + tolerance
                )
            )
        ]
        
        if not invalid_ranges.empty:
            raise ValueError(
                "Label-sensitivity metric range must satisfy "
                "min <= mean <= max."
            )

        return validated

    def load_results(
        self,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
    ]:
        """
        Load and validate label-sensitivity result files.
        """

        if not self.input_directory.exists():
            raise FileNotFoundError(
                "Label-sensitivity input directory was not "
                f"found: {self.input_directory}"
            )

        if not self.distribution_path.exists():
            raise FileNotFoundError(
                "Label-distribution file was not found: "
                f"{self.distribution_path}"
            )

        if not self.summary_path.exists():
            raise FileNotFoundError(
                "Label-sensitivity summary file was not found: "
                f"{self.summary_path}"
            )

        distribution = self._read_csv(
            path=self.distribution_path,
            empty_message=(
                "Label-distribution file is empty."
            ),
        )

        summary = self._read_csv(
            path=self.summary_path,
            empty_message=(
                "Label-sensitivity summary file is empty."
            ),
        )

        distribution = (
            self._validate_distribution(
                distribution
            )
        )

        summary = self._validate_summary(
            summary
        )

        distribution = self._sort_by_scenario(
            distribution
        )

        summary = self._sort_by_scenario(
            summary
        )

        return (
            distribution,
            summary,
        )

    @staticmethod
    def create_distribution_table(
        distributions: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create a compact dissertation-ready label-distribution
        table.
        """

        columns = [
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
            "cv_status",
            "cv_skip_reason",
        ]

        table = distributions[
            columns
        ].copy()

        table.insert(
            loc=10,
            column="positive_rate_percent",
            value=(
                table["positive_rate"]
                * 100.0
            ),
        )

        decimal_columns = [
            "drift_threshold",
            "flow_variability_threshold",
            "positive_rate",
            "positive_rate_percent",
        ]

        table[decimal_columns] = (
            table[decimal_columns]
            .round(6)
        )

        return table

    @classmethod
    def create_metric_comparison(
        cls,
        summary_results: pd.DataFrame,
        metric: str,
    ) -> pd.DataFrame:
        """
        Create a comparison table for one evaluation metric.
        """

        normalized_metric = str(
            metric
        ).strip().lower()

        if normalized_metric not in (
            cls.VALID_COMPARISON_METRICS
        ):
            raise ValueError(
                "Unsupported label-sensitivity comparison "
                f"metric: '{metric}'."
            )

        comparison = summary_results[
            summary_results["metric"]
            .astype(str)
            .str.lower()
            == normalized_metric
        ].copy()

        if comparison.empty:
            raise ValueError(
                "No label-sensitivity results were found for "
                f"metric '{normalized_metric}'."
            )

        columns = [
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

        comparison = comparison[
            columns
        ]

        numeric_columns = [
            "mean",
            "std",
            "min",
            "max",
        ]

        comparison[numeric_columns] = (
            comparison[numeric_columns]
            .round(6)
        )

        if "scenario_key" in (
            summary_results.columns
        ):
            scenario_lookup = (
                summary_results[
                    [
                        "dataset_name",
                        "scenario_name",
                        "scenario_key",
                    ]
                ]
                .drop_duplicates()
            )

            comparison = comparison.merge(
                scenario_lookup,
                on=[
                    "dataset_name",
                    "scenario_name",
                ],
                how="left",
            )

            comparison = cls._sort_by_scenario(
                comparison
            ).drop(
                columns=[
                    "scenario_key",
                ]
            )

        return comparison.reset_index(
            drop=True
        )

    @staticmethod
    def create_complete_summary(
        distributions: pd.DataFrame,
        f1_comparison: pd.DataFrame,
        pr_auc_comparison: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge label distributions with F1 and PR-AUC results.

        Skipped scenarios retain their distribution information and
        receive missing metric values.
        """

        complete = distributions.copy()

        f1_metrics = f1_comparison[
            [
                "dataset_name",
                "scenario_name",
                "feature_set",
                "model_name",
                "n_folds",
                "mean",
                "std",
                "min",
                "max",
            ]
        ].rename(
            columns={
                "mean": "f1_mean",
                "std": "f1_std",
                "min": "f1_min",
                "max": "f1_max",
            }
        )

        pr_auc_metrics = pr_auc_comparison[
            [
                "dataset_name",
                "scenario_name",
                "mean",
                "std",
                "min",
                "max",
            ]
        ].rename(
            columns={
                "mean": "pr_auc_mean",
                "std": "pr_auc_std",
                "min": "pr_auc_min",
                "max": "pr_auc_max",
            }
        )

        complete = complete.merge(
            f1_metrics,
            on=[
                "dataset_name",
                "scenario_name",
            ],
            how="left",
        )

        complete = complete.merge(
            pr_auc_metrics,
            on=[
                "dataset_name",
                "scenario_name",
            ],
            how="left",
        )

        return complete

    def plot_positive_rate(
        self,
        distribution_table: pd.DataFrame,
    ) -> Path:
        """
        Plot positive-label rates for every dataset and scenario.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        pivot = distribution_table.pivot(
            index="dataset_name",
            columns="scenario_name",
            values="positive_rate_percent",
        )

        ordered_columns = [
            scenario
            for scenario in [
                "Conservative",
                "Baseline",
                "Moderate",
                "Liberal",
            ]
            if scenario in pivot.columns
        ]

        remaining_columns = [
            column
            for column in pivot.columns
            if column not in ordered_columns
        ]

        pivot = pivot[
            ordered_columns
            + remaining_columns
        ]

        axis = pivot.plot(
            kind="bar",
            figsize=(11, 7),
        )

        axis.set_title(
            "Positive Label Rate by Dataset and Scenario"
        )

        axis.set_xlabel(
            "Dataset"
        )

        axis.set_ylabel(
            "Positive labels (%)"
        )

        axis.tick_params(
            axis="x",
            rotation=0,
        )

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        axis.legend(
            title="Label scenario"
        )

        figure = axis.get_figure()

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "label_positive_rate_comparison."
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

    def plot_metric_comparison(
        self,
        comparison: pd.DataFrame,
        metric: str,
        display_name: str,
    ) -> Path:
        """
        Plot mean repeated-CV performance by dataset and scenario.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        pivot = comparison.pivot(
            index="dataset_name",
            columns="scenario_name",
            values="mean",
        )

        ordered_columns = [
            scenario
            for scenario in [
                "Conservative",
                "Baseline",
                "Moderate",
                "Liberal",
            ]
            if scenario in pivot.columns
        ]

        remaining_columns = [
            column
            for column in pivot.columns
            if column not in ordered_columns
        ]

        pivot = pivot[
            ordered_columns
            + remaining_columns
        ]

        axis = pivot.plot(
            kind="bar",
            figsize=(11, 7),
        )

        axis.set_title(
            f"{display_name} by Dataset and Label Scenario"
        )

        axis.set_xlabel(
            "Dataset"
        )

        axis.set_ylabel(
            f"Mean {display_name}"
        )

        axis.set_ylim(
            0.0,
            1.05,
        )

        axis.tick_params(
            axis="x",
            rotation=0,
        )

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        axis.legend(
            title="Label scenario"
        )

        figure = axis.get_figure()

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                f"label_{metric}_comparison."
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
        Convert a DataFrame to Markdown.
        """

        return dataframe.to_markdown(
            index=False
        )

    def save_markdown_report(
        self,
        distribution_table: pd.DataFrame,
        f1_comparison: pd.DataFrame,
        pr_auc_comparison: pd.DataFrame,
        output_path: Path,
    ) -> None:
        """
        Save the consolidated Markdown report.
        """

        markdown = "\n".join(
            [
                "# Label Sensitivity Analysis",
                "",
                (
                    "This report compares the effect of alternative "
                    "rule-based label thresholds on class "
                    "distribution and repeated stratified "
                    "cross-validation performance."
                ),
                "",
                "## Label Distribution",
                "",
                self._markdown_table(
                    distribution_table
                ),
                "",
                "## F1 Comparison",
                "",
                self._markdown_table(
                    f1_comparison
                ),
                "",
                "## PR-AUC Comparison",
                "",
                self._markdown_table(
                    pr_auc_comparison
                ),
                "",
                "## Scientific Interpretation",
                "",
                (
                    "The target labels are synthetic and are generated "
                    "directly from engineered features such as drift "
                    "score, flow variability, distress count and "
                    "coping count. These same signals are available to "
                    "the classifier. Consequently, high F1 and PR-AUC "
                    "values demonstrate that the model can recover the "
                    "synthetic labeling heuristic. They must not be "
                    "interpreted as evidence of clinical prediction or "
                    "clinical effectiveness."
                ),
                "",
                (
                    "Scenarios marked as skipped remain visible in the "
                    "label-distribution table, but no F1 or PR-AUC "
                    "results are reported for them because repeated "
                    "stratified cross-validation could not be performed "
                    "reliably."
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
        distributions: pd.DataFrame,
        summary_results: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Generate and save all label-sensitivity reports.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        distribution_table = (
            self.create_distribution_table(
                distributions
            )
        )

        f1_comparison = (
            self.create_metric_comparison(
                summary_results=summary_results,
                metric="f1",
            )
        )

        pr_auc_comparison = (
            self.create_metric_comparison(
                summary_results=summary_results,
                metric="pr_auc",
            )
        )

        complete_summary = (
            self.create_complete_summary(
                distributions=distributions,
                f1_comparison=f1_comparison,
                pr_auc_comparison=(
                    pr_auc_comparison
                ),
            )
        )

        complete_path = (
            self.output_directory
            / "label_sensitivity_complete.csv"
        )

        distribution_path = (
            self.output_directory
            / "label_distribution_summary.csv"
        )

        f1_path = (
            self.output_directory
            / "label_f1_comparison.csv"
        )

        pr_auc_path = (
            self.output_directory
            / "label_pr_auc_comparison.csv"
        )

        markdown_path = (
            self.output_directory
            / "label_sensitivity_report.md"
        )

        complete_summary.to_csv(
            complete_path,
            index=False,
        )

        distribution_table.to_csv(
            distribution_path,
            index=False,
        )

        f1_comparison.to_csv(
            f1_path,
            index=False,
        )

        pr_auc_comparison.to_csv(
            pr_auc_path,
            index=False,
        )

        self.save_markdown_report(
            distribution_table=(
                distribution_table
            ),
            f1_comparison=f1_comparison,
            pr_auc_comparison=(
                pr_auc_comparison
            ),
            output_path=markdown_path,
        )

        positive_rate_plot = (
            self.plot_positive_rate(
                distribution_table
            )
        )

        f1_comparison_plot = (
            self.plot_metric_comparison(
                comparison=f1_comparison,
                metric="f1",
                display_name="F1",
            )
        )

        pr_auc_comparison_plot = (
            self.plot_metric_comparison(
                comparison=pr_auc_comparison,
                metric="pr_auc",
                display_name="PR-AUC",
            )
        )

        logger.info(
            "Saved label-sensitivity reports to: %s",
            self.output_directory,
        )

        return {
            "complete_summary": complete_path,
            "distribution_summary": (
                distribution_path
            ),
            "f1_comparison": f1_path,
            "pr_auc_comparison": (
                pr_auc_path
            ),
            "markdown_report": (
                markdown_path
            ),
            "positive_rate_plot": (
                positive_rate_plot
            ),
            "f1_comparison_plot": (
                f1_comparison_plot
            ),
            "pr_auc_comparison_plot": (
                pr_auc_comparison_plot
            ),
        }

    def run(
        self,
    ) -> dict[str, Path]:
        """
        Generate all consolidated label-sensitivity reports.
        """

        logger.info("=" * 70)
        logger.info(
            "Label Sensitivity Reporter Started"
        )
        logger.info("=" * 70)

        (
            distributions,
            summary_results,
        ) = self.load_results()

        logger.info(
            "Loaded %d label-distribution rows and "
            "%d summary rows.",
            len(distributions),
            len(summary_results),
        )

        generated_files = self.save_reports(
            distributions=distributions,
            summary_results=summary_results,
        )

        logger.info("=" * 70)
        logger.info(
            "Label Sensitivity Reporter Finished"
        )
        logger.info("=" * 70)

        return generated_files