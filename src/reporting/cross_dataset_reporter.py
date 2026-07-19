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


class CrossDatasetReporter:
    """
    Generate dissertation-ready reports from cross-dataset
    generalization results.

    Expected input:

        cross_dataset_results.csv

    Generated outputs include:

        summary tables
        transfer matrices
        heatmaps
        threshold comparison plots
        source-transfer summaries
    """

    REQUIRED_COLUMNS = {
        "source_dataset_key",
        "source_dataset_name",
        "target_dataset_key",
        "target_dataset_name",
        "feature_set",
        "model_name",
        "threshold_type",
        "threshold",
        "actual_positive",
        "false_positive",
        "false_negative",
        "true_positive",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
    }

    VALID_TRANSFER_METRICS = {
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
    }

    def __init__(
        self,
        input_path: str | Path | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        configured_input = (
            input_path
            if input_path is not None
            else Config.get(
                "cross_dataset.results_path",
                (
                    "data/reports/cross_dataset/"
                    "cross_dataset_results.csv"
                ),
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                "cross_dataset.reporter.output_directory",
                "data/reports/cross_dataset/reporter",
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
                "cross_dataset.reporter.image_format",
                "png",
            )
        ).lower()

        self.dpi = int(
            Config.get(
                "cross_dataset.reporter.dpi",
                300,
            )
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if self.image_format not in {
            "png",
            "pdf",
            "svg",
        }:
            raise ValueError(
                "Unsupported cross-dataset image format: "
                f"'{self.image_format}'."
            )

    def load_results(
        self,
    ) -> pd.DataFrame:
        """
        Load and validate the consolidated cross-dataset results.
        """

        if not self.input_path.exists():
            raise FileNotFoundError(
                "Cross-dataset result file was not found: "
                f"{self.input_path}"
            )

        try:
            results = pd.read_csv(
                self.input_path
            )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "Cross-dataset result file is empty."
            ) from exc

        if results.empty:
            raise ValueError(
                "Cross-dataset result file is empty."
            )

        missing_columns = (
            self.REQUIRED_COLUMNS
            - set(results.columns)
        )

        if missing_columns:
            raise ValueError(
                "Cross-dataset result file is missing columns: "
                f"{sorted(missing_columns)}"
            )

        same_dataset = (
            results["source_dataset_key"]
            == results["target_dataset_key"]
        )

        if same_dataset.any():
            raise ValueError(
                "Cross-dataset rows must use different source "
                "and target datasets."
            )

        duplicate_rows = results.duplicated(
            subset=[
                "source_dataset_key",
                "target_dataset_key",
                "feature_set",
                "model_name",
                "threshold_type",
            ],
            keep=False,
        )

        if duplicate_rows.any():
            raise ValueError(
                "Duplicate cross-dataset result rows were found:\n"
                f"{results.loc[duplicate_rows].to_string(index=False)}"
            )

        numeric_columns = [
            "threshold",
            "actual_positive",
            "false_positive",
            "false_negative",
            "true_positive",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
        ]

        for column in numeric_columns:
            results[column] = pd.to_numeric(
                results[column],
                errors="raise",
            )

        return (
            results.sort_values(
                [
                    "feature_set",
                    "model_name",
                    "source_dataset_name",
                    "target_dataset_name",
                    "threshold_type",
                ]
            )
            .reset_index(drop=True)
        )

    @staticmethod
    def create_summary_table(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create a compact dissertation-ready result table.
        """

        columns = [
            "source_dataset_name",
            "target_dataset_name",
            "feature_set",
            "model_name",
            "threshold_type",
            "threshold",
            "actual_positive",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
            "false_positive",
            "false_negative",
            "true_positive",
        ]

        summary = results[
            columns
        ].copy()

        decimal_columns = [
            "threshold",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
        ]

        summary[decimal_columns] = (
            summary[decimal_columns]
            .round(6)
        )

        return summary

    def create_transfer_matrix(
        self,
        results: pd.DataFrame,
        feature_set: str,
        threshold_type: str,
        metric: str = "f1",
    ) -> pd.DataFrame:
        """
        Create a source-by-target transfer matrix.

        Rows represent training/source datasets.
        Columns represent evaluation/target datasets.
        """

        if metric not in self.VALID_TRANSFER_METRICS:
            raise ValueError(
                "Unsupported transfer-matrix metric: "
                f"'{metric}'."
            )

        subset = results[
            (
                results["feature_set"]
                == feature_set
            )
            & (
                results["threshold_type"]
                == threshold_type
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                "No cross-dataset rows were found for "
                f"feature_set='{feature_set}' and "
                f"threshold_type='{threshold_type}'."
            )

        duplicate_pairs = subset.duplicated(
            subset=[
                "source_dataset_name",
                "target_dataset_name",
            ],
            keep=False,
        )

        if duplicate_pairs.any():
            raise ValueError(
                "Transfer matrix requires one result per "
                "source-target pair."
            )

        source_names = sorted(
            set(
                results[
                    "source_dataset_name"
                ]
            )
            | set(
                results[
                    "target_dataset_name"
                ]
            )
        )

        matrix = subset.pivot(
            index="source_dataset_name",
            columns="target_dataset_name",
            values=metric,
        )

        matrix = matrix.reindex(
            index=source_names,
            columns=source_names,
        )

        for dataset_name in source_names:
            matrix.loc[
                dataset_name,
                dataset_name,
            ] = np.nan

        matrix.index.name = (
            "Source dataset"
        )

        matrix.columns.name = (
            "Target dataset"
        )

        return matrix

    @staticmethod
    def create_threshold_comparison(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Summarize average transfer performance by feature set
        and threshold strategy.
        """

        comparison = (
            results.groupby(
                [
                    "feature_set",
                    "threshold_type",
                ],
                as_index=False,
            )
            .agg(
                mean_precision=(
                    "precision",
                    "mean",
                ),
                mean_recall=(
                    "recall",
                    "mean",
                ),
                mean_f1=(
                    "f1",
                    "mean",
                ),
                mean_roc_auc=(
                    "roc_auc",
                    "mean",
                ),
                mean_pr_auc=(
                    "pr_auc",
                    "mean",
                ),
                experiment_count=(
                    "f1",
                    "size",
                ),
            )
            .sort_values(
                [
                    "feature_set",
                    "threshold_type",
                ]
            )
            .reset_index(drop=True)
        )

        metric_columns = [
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "mean_roc_auc",
            "mean_pr_auc",
        ]

        comparison[metric_columns] = (
            comparison[metric_columns]
            .round(6)
        )

        return comparison

    @staticmethod
    def create_source_summary(
        results: pd.DataFrame,
        feature_set: str,
        threshold_type: str,
    ) -> pd.DataFrame:
        """
        Summarize how well each source dataset transfers to other
        target datasets.
        """

        subset = results[
            (
                results["feature_set"]
                == feature_set
            )
            & (
                results["threshold_type"]
                == threshold_type
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                "No source-summary rows were found for "
                f"feature_set='{feature_set}' and "
                f"threshold_type='{threshold_type}'."
            )

        summary = (
            subset.groupby(
                "source_dataset_name",
                as_index=False,
            )
            .agg(
                mean_precision=(
                    "precision",
                    "mean",
                ),
                mean_recall=(
                    "recall",
                    "mean",
                ),
                mean_f1=(
                    "f1",
                    "mean",
                ),
                mean_roc_auc=(
                    "roc_auc",
                    "mean",
                ),
                mean_pr_auc=(
                    "pr_auc",
                    "mean",
                ),
                target_count=(
                    "target_dataset_name",
                    "nunique",
                ),
            )
            .sort_values(
                "mean_f1",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        metric_columns = [
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "mean_roc_auc",
            "mean_pr_auc",
        ]

        summary[metric_columns] = (
            summary[metric_columns]
            .round(6)
        )

        return summary

    @staticmethod
    def create_target_summary(
        results: pd.DataFrame,
        feature_set: str,
        threshold_type: str,
    ) -> pd.DataFrame:
        """
        Summarize how easily each target dataset is predicted by
        models trained on other datasets.
        """

        subset = results[
            (
                results["feature_set"]
                == feature_set
            )
            & (
                results["threshold_type"]
                == threshold_type
            )
        ].copy()

        if subset.empty:
            raise ValueError(
                "No target-summary rows were found for "
                f"feature_set='{feature_set}' and "
                f"threshold_type='{threshold_type}'."
            )

        summary = (
            subset.groupby(
                "target_dataset_name",
                as_index=False,
            )
            .agg(
                mean_precision=(
                    "precision",
                    "mean",
                ),
                mean_recall=(
                    "recall",
                    "mean",
                ),
                mean_f1=(
                    "f1",
                    "mean",
                ),
                mean_roc_auc=(
                    "roc_auc",
                    "mean",
                ),
                mean_pr_auc=(
                    "pr_auc",
                    "mean",
                ),
                source_count=(
                    "source_dataset_name",
                    "nunique",
                ),
            )
            .sort_values(
                "mean_f1",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        metric_columns = [
            "mean_precision",
            "mean_recall",
            "mean_f1",
            "mean_roc_auc",
            "mean_pr_auc",
        ]

        summary[metric_columns] = (
            summary[metric_columns]
            .round(6)
        )

        return summary

    @staticmethod
    def save_markdown_table(
        dataframe: pd.DataFrame,
        output_path: Path,
        title: str,
    ) -> None:
        """
        Save a DataFrame as a titled Markdown table.
        """

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        markdown = (
            f"# {title}\n\n"
            + dataframe.to_markdown(
                index=False
            )
            + "\n"
        )

        output_path.write_text(
            markdown,
            encoding="utf-8",
        )

    def plot_transfer_heatmap(
        self,
        matrix: pd.DataFrame,
        feature_set: str,
        threshold_type: str,
        metric: str,
    ) -> Path:
        """
        Plot a source-target transfer matrix.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure, axis = plt.subplots(
            figsize=(9, 7)
        )

        masked_values = np.ma.masked_invalid(
            matrix.to_numpy(
                dtype=float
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
                len(matrix.columns)
            )
        )

        axis.set_xticklabels(
            matrix.columns,
            rotation=35,
            ha="right",
        )

        axis.set_yticks(
            range(
                len(matrix.index)
            )
        )

        axis.set_yticklabels(
            matrix.index,
        )

        axis.set_xlabel(
            "Target dataset"
        )

        axis.set_ylabel(
            "Source dataset"
        )

        axis.set_title(
            "Cross-Dataset Transfer Matrix\n"
            f"{feature_set.title()} features — "
            f"{threshold_type.replace('_', ' ').title()} "
            f"threshold — {metric.upper()}"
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
                    if pd.isna(value)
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
            metric.upper()
        )

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                f"{feature_set}_"
                f"{threshold_type}_"
                f"{metric}_transfer_heatmap."
                f"{self.image_format}"
            )
        )

        figure.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
        )

        plt.close(figure)

        return output_path

    def plot_threshold_comparison(
        self,
        comparison: pd.DataFrame,
    ) -> Path:
        """
        Plot mean F1 by feature set and threshold strategy.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        pivot = comparison.pivot(
            index="feature_set",
            columns="threshold_type",
            values="mean_f1",
        )

        axis = pivot.plot(
            kind="bar",
            figsize=(10, 7),
        )

        axis.set_title(
            "Mean Cross-Dataset F1 by Feature Set "
            "and Threshold Strategy"
        )

        axis.set_xlabel(
            "Feature set"
        )

        axis.set_ylabel(
            "Mean F1"
        )

        axis.set_ylim(
            0.0,
            1.0,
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
            title="Threshold strategy"
        )

        figure = axis.get_figure()

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "cross_dataset_threshold_comparison."
                f"{self.image_format}"
            )
        )

        figure.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
        )

        plt.close(figure)

        return output_path

    def plot_source_transfer(
        self,
        source_summary: pd.DataFrame,
    ) -> Path:
        """
        Plot average combined-feature source transfer performance.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        plot_data = source_summary.sort_values(
            "mean_f1",
            ascending=True,
        )

        figure, axis = plt.subplots(
            figsize=(9, 6)
        )

        axis.barh(
            plot_data[
                "source_dataset_name"
            ],
            plot_data["mean_f1"],
        )

        axis.set_title(
            "Average Cross-Dataset F1 by Source Dataset\n"
            "Combined Features — Source-Optimized Threshold"
        )

        axis.set_xlabel(
            "Mean F1 across target datasets"
        )

        axis.set_ylabel(
            "Source dataset"
        )

        axis.set_xlim(
            0.0,
            1.0,
        )

        axis.grid(
            axis="x",
            alpha=0.3,
        )

        for row_index, row in (
            plot_data.reset_index(
                drop=True
            ).iterrows()
        ):
            axis.text(
                row["mean_f1"] + 0.01,
                row_index,
                f"{row['mean_f1']:.3f}",
                va="center",
            )

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "cross_dataset_source_transfer."
                f"{self.image_format}"
            )
        )

        figure.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
        )

        plt.close(figure)

        return output_path

    def save_reports(
        self,
        results: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Generate and save all cross-dataset reports.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary = self.create_summary_table(
            results
        )

        threshold_comparison = (
            self.create_threshold_comparison(
                results
            )
        )

        source_summary = (
            self.create_source_summary(
                results=results,
                feature_set="combined",
                threshold_type=(
                    "source_optimized"
                ),
            )
        )

        target_summary = (
            self.create_target_summary(
                results=results,
                feature_set="combined",
                threshold_type=(
                    "source_optimized"
                ),
            )
        )

        combined_matrix = (
            self.create_transfer_matrix(
                results=results,
                feature_set="combined",
                threshold_type=(
                    "source_optimized"
                ),
                metric="f1",
            )
        )

        temporal_matrix = (
            self.create_transfer_matrix(
                results=results,
                feature_set="temporal",
                threshold_type=(
                    "source_optimized"
                ),
                metric="f1",
            )
        )

        summary_csv = (
            self.output_directory
            / "cross_dataset_summary.csv"
        )

        summary_markdown = (
            self.output_directory
            / "cross_dataset_summary.md"
        )

        threshold_comparison_csv = (
            self.output_directory
            / "cross_dataset_threshold_comparison.csv"
        )

        source_summary_csv = (
            self.output_directory
            / "cross_dataset_source_summary.csv"
        )

        target_summary_csv = (
            self.output_directory
            / "cross_dataset_target_summary.csv"
        )

        combined_matrix_csv = (
            self.output_directory
            / (
                "combined_source_optimized_"
                "f1_transfer_matrix.csv"
            )
        )

        temporal_matrix_csv = (
            self.output_directory
            / (
                "temporal_source_optimized_"
                "f1_transfer_matrix.csv"
            )
        )

        summary.to_csv(
            summary_csv,
            index=False,
        )

        self.save_markdown_table(
            dataframe=summary,
            output_path=summary_markdown,
            title=(
                "Cross-Dataset Generalization Summary"
            ),
        )

        threshold_comparison.to_csv(
            threshold_comparison_csv,
            index=False,
        )

        source_summary.to_csv(
            source_summary_csv,
            index=False,
        )

        target_summary.to_csv(
            target_summary_csv,
            index=False,
        )

        combined_matrix.to_csv(
            combined_matrix_csv,
        )

        temporal_matrix.to_csv(
            temporal_matrix_csv,
        )

        combined_heatmap = (
            self.plot_transfer_heatmap(
                matrix=combined_matrix,
                feature_set="combined",
                threshold_type=(
                    "source_optimized"
                ),
                metric="f1",
            )
        )

        temporal_heatmap = (
            self.plot_transfer_heatmap(
                matrix=temporal_matrix,
                feature_set="temporal",
                threshold_type=(
                    "source_optimized"
                ),
                metric="f1",
            )
        )

        threshold_comparison_plot = (
            self.plot_threshold_comparison(
                threshold_comparison
            )
        )

        source_transfer_plot = (
            self.plot_source_transfer(
                source_summary
            )
        )

        logger.info(
            "Saved cross-dataset reports to: %s",
            self.output_directory,
        )

        return {
            "summary_csv": summary_csv,
            "summary_markdown": (
                summary_markdown
            ),
            "threshold_comparison_csv": (
                threshold_comparison_csv
            ),
            "source_summary_csv": (
                source_summary_csv
            ),
            "target_summary_csv": (
                target_summary_csv
            ),
            "combined_transfer_matrix_csv": (
                combined_matrix_csv
            ),
            "temporal_transfer_matrix_csv": (
                temporal_matrix_csv
            ),
            "combined_heatmap": (
                combined_heatmap
            ),
            "temporal_heatmap": (
                temporal_heatmap
            ),
            "threshold_comparison_plot": (
                threshold_comparison_plot
            ),
            "source_transfer_plot": (
                source_transfer_plot
            ),
        }

    def run(
        self,
    ) -> dict[str, Path]:
        """
        Generate every cross-dataset report.
        """

        logger.info("=" * 70)
        logger.info("Cross-Dataset Reporter Started")
        logger.info("=" * 70)

        results = self.load_results()

        logger.info(
            "Loaded %d cross-dataset result rows.",
            len(results),
        )

        generated_files = (
            self.save_reports(
                results
            )
        )

        logger.info("=" * 70)
        logger.info("Cross-Dataset Reporter Finished")
        logger.info("=" * 70)

        return generated_files