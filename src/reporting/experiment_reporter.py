from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ExperimentReporter:
    """
    Generate dissertation-ready tables and figures from the
    consolidated experiment-results CSV.
    """

    REQUIRED_COLUMNS = {
        "dataset_name",
        "feature_set",
        "model_name",
        "test_samples",
        "actual_positive",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    }

    METRIC_COLUMNS = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    ]

    DISPLAY_NAMES = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "specificity": "Specificity",
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
    }

    def __init__(self) -> None:
        experiment_directory = Path(
            Config.get(
                "experiments.output_directory",
                "data/reports/experiments",
            )
        )

        results_filename = str(
            Config.get(
                "experiments.results_file",
                "experiment_results.csv",
            )
        )

        self.results_path = (
            experiment_directory
            / results_filename
        )

        self.output_directory = Path(
            Config.get(
                "experiments.reporter.output_directory",
                (
                    "data/reports/experiments/"
                    "reporter"
                ),
            )
        )

        self.primary_metric = str(
            Config.get(
                "experiments.reporter.primary_metric",
                "pr_auc",
            )
        ).lower()

        self.image_format = str(
            Config.get(
                "experiments.reporter.image_format",
                "png",
            )
        ).lower()

        self.dpi = int(
            Config.get(
                "experiments.reporter.dpi",
                300,
            )
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if self.primary_metric not in self.METRIC_COLUMNS:
            raise ValueError(
                "Unsupported reporter primary metric: "
                f"'{self.primary_metric}'. Expected one of "
                f"{self.METRIC_COLUMNS}"
            )

        if self.image_format not in {
            "png",
            "pdf",
            "svg",
        }:
            raise ValueError(
                "Unsupported reporter image format: "
                f"'{self.image_format}'."
            )

    def load_results(self) -> pd.DataFrame:
        """
        Load and validate consolidated experiment results.
        """

        if not self.results_path.exists():
            raise FileNotFoundError(
                "Experiment results file was not found: "
                f"{self.results_path}"
            )

        results = pd.read_csv(
            self.results_path
        )

        missing_columns = (
            self.REQUIRED_COLUMNS
            - set(results.columns)
        )

        if missing_columns:
            raise ValueError(
                "Experiment results are missing required "
                f"columns: {sorted(missing_columns)}"
            )

        if results.empty:
            raise ValueError(
                "Experiment results file is empty."
            )

        for metric in self.METRIC_COLUMNS:
            results[metric] = pd.to_numeric(
                results[metric],
                errors="coerce",
            )

        results["actual_positive"] = pd.to_numeric(
            results["actual_positive"],
            errors="coerce",
        )

        invalid_metrics = results[
            self.METRIC_COLUMNS
        ].isna().any(axis=1)

        if invalid_metrics.any():
            invalid_rows = (
                results.index[invalid_metrics]
                .tolist()
            )

            raise ValueError(
                "Experiment results contain missing or "
                "invalid metric values at rows: "
                f"{invalid_rows}"
            )

        return results

    def create_summary_table(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create the main dissertation model-comparison table.
        """

        columns = [
            "dataset_name",
            "feature_set",
            "model_name",
            "test_samples",
            "actual_positive",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
            "true_positive",
            "false_positive",
            "false_negative",
            "true_negative",
        ]

        summary = results[
            columns
        ].copy()

        summary = summary.sort_values(
            [
                "dataset_name",
                "feature_set",
                "model_name",
            ]
        ).reset_index(drop=True)

        metric_columns = [
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
        ]

        summary[metric_columns] = (
            summary[metric_columns]
            .round(6)
        )

        return summary

    def create_static_temporal_comparison(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compare static and temporal performance within each
        dataset and model.
        """

        comparison_source = results[
            results["feature_set"].isin(
                [
                    "static",
                    "temporal",
                ]
            )
        ].copy()

        if comparison_source.empty:
            raise ValueError(
                "No static or temporal experiment rows "
                "were found."
            )

        pivot = comparison_source.pivot_table(
            index=[
                "dataset_name",
                "model_name",
            ],
            columns="feature_set",
            values=self.primary_metric,
            aggfunc="first",
        ).reset_index()

        pivot.columns.name = None

        if "static" not in pivot.columns:
            pivot["static"] = pd.NA

        if "temporal" not in pivot.columns:
            pivot["temporal"] = pd.NA

        pivot = pivot.rename(
            columns={
                "static": (
                    f"static_{self.primary_metric}"
                ),
                "temporal": (
                    f"temporal_{self.primary_metric}"
                ),
            }
        )

        static_column = (
            f"static_{self.primary_metric}"
        )

        temporal_column = (
            f"temporal_{self.primary_metric}"
        )

        pivot["absolute_improvement"] = (
            pivot[temporal_column]
            - pivot[static_column]
        )

        pivot["relative_improvement"] = (
            pivot["absolute_improvement"]
            / pivot[static_column].replace(
                0,
                pd.NA,
            )
        )

        numeric_columns = [
            static_column,
            temporal_column,
            "absolute_improvement",
            "relative_improvement",
        ]

        pivot[numeric_columns] = (
            pivot[numeric_columns]
            .astype("Float64")
            .round(6)
        )

        return pivot.sort_values(
            [
                "dataset_name",
                "model_name",
            ]
        ).reset_index(drop=True)

    def create_best_models_table(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Select the highest-scoring model for each dataset and
        feature set using the configured primary metric.
        """

        best_indices = (
            results.groupby(
                [
                    "dataset_name",
                    "feature_set",
                ]
            )[self.primary_metric]
            .idxmax()
        )

        best_models = results.loc[
            best_indices,
            [
                "dataset_name",
                "feature_set",
                "model_name",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ],
        ].copy()

        metric_columns = [
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]

        best_models[metric_columns] = (
            best_models[metric_columns]
            .round(6)
        )

        return best_models.sort_values(
            [
                "dataset_name",
                "feature_set",
            ]
        ).reset_index(drop=True)

    @staticmethod
    def _save_markdown(
        dataframe: pd.DataFrame,
        output_path: Path,
        title: str,
    ) -> None:
        """
        Save a dataframe as a dissertation-friendly Markdown
        table.
        """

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

    def _save_table_outputs(
        self,
        summary: pd.DataFrame,
        comparison: pd.DataFrame,
        best_models: pd.DataFrame,
    ) -> None:
        """
        Save CSV and Markdown versions of all tables.
        """

        summary.to_csv(
            self.output_directory
            / "model_comparison_table.csv",
            index=False,
        )

        comparison.to_csv(
            self.output_directory
            / "static_vs_temporal_table.csv",
            index=False,
        )

        best_models.to_csv(
            self.output_directory
            / "best_models_table.csv",
            index=False,
        )

        self._save_markdown(
            summary,
            self.output_directory
            / "model_comparison_table.md",
            "Model Comparison Results",
        )

        self._save_markdown(
            comparison,
            self.output_directory
            / "static_vs_temporal_table.md",
            "Static versus Temporal Comparison",
        )

        self._save_markdown(
            best_models,
            self.output_directory
            / "best_models_table.md",
            "Best Model by Dataset and Feature Set",
        )

    def plot_metric_comparison(
        self,
        results: pd.DataFrame,
        metric: str,
    ) -> Path:
        """
        Create a grouped comparison chart for one metric.
        """

        if metric not in self.METRIC_COLUMNS:
            raise ValueError(
                f"Unsupported plot metric: {metric}"
            )

        plot_data = results.copy()

        plot_data["experiment"] = (
            plot_data["dataset_name"]
            + "\n"
            + plot_data["feature_set"].str.title()
            + "\n"
            + plot_data["model_name"]
        )

        figure, axis = plt.subplots(
            figsize=(14, 7)
        )

        axis.bar(
            plot_data["experiment"],
            plot_data[metric],
        )

        axis.set_title(
            f"{self.DISPLAY_NAMES[metric]} "
            "Across Experiments"
        )

        axis.set_xlabel(
            "Dataset, feature set and classifier"
        )

        axis.set_ylabel(
            self.DISPLAY_NAMES[metric]
        )

        axis.set_ylim(
            bottom=0
        )

        axis.tick_params(
            axis="x",
            rotation=60,
        )

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                f"{metric}_comparison."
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

    def plot_static_vs_temporal(
        self,
        results: pd.DataFrame,
        metric: str,
    ) -> Path:
        """
        Create a direct static-versus-temporal comparison chart.
        """

        comparison = results[
            results["feature_set"].isin(
                [
                    "static",
                    "temporal",
                ]
            )
        ].copy()

        comparison["group"] = (
            comparison["dataset_name"]
            + "\n"
            + comparison["model_name"]
        )

        pivot = comparison.pivot_table(
            index="group",
            columns="feature_set",
            values=metric,
            aggfunc="first",
        )

        ordered_columns = [
            column
            for column in [
                "static",
                "temporal",
            ]
            if column in pivot.columns
        ]

        pivot = pivot[
            ordered_columns
        ]

        axis = pivot.plot(
            kind="bar",
            figsize=(12, 7),
        )

        axis.set_title(
            "Static versus Temporal "
            f"{self.DISPLAY_NAMES[metric]}"
        )

        axis.set_xlabel(
            "Dataset and classifier"
        )

        axis.set_ylabel(
            self.DISPLAY_NAMES[metric]
        )

        axis.set_ylim(
            bottom=0
        )

        axis.tick_params(
            axis="x",
            rotation=45,
        )

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        axis.legend(
            title="Feature set"
        )

        figure = axis.get_figure()
        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                f"static_vs_temporal_{metric}."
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

    def plot_confusion_counts(
        self,
        results: pd.DataFrame,
    ) -> Path:
        """
        Plot TP, FP and FN counts for each experiment.

        TN is omitted because extreme class imbalance makes it
        much larger than the other confusion-matrix values.
        """

        plot_data = results.copy()

        plot_data["experiment"] = (
            plot_data["dataset_name"]
            + "\n"
            + plot_data["feature_set"].str.title()
            + "\n"
            + plot_data["model_name"]
        )

        confusion_data = (
            plot_data.set_index(
                "experiment"
            )[
                [
                    "true_positive",
                    "false_positive",
                    "false_negative",
                ]
            ]
        )

        axis = confusion_data.plot(
            kind="bar",
            figsize=(14, 7),
        )

        axis.set_title(
            "Positive-Class Confusion Counts"
        )

        axis.set_xlabel(
            "Dataset, feature set and classifier"
        )

        axis.set_ylabel(
            "Number of test samples"
        )

        axis.tick_params(
            axis="x",
            rotation=60,
        )

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        figure = axis.get_figure()
        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "positive_confusion_counts."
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

    def run(self) -> dict[str, Path]:
        """
        Generate every configured table and figure.
        """

        logger.info("=" * 70)
        logger.info("Experiment Reporter Started")
        logger.info("=" * 70)

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        results = self.load_results()

        logger.info(
            "Loaded %d experiment result rows from %s",
            len(results),
            self.results_path,
        )

        summary = self.create_summary_table(
            results
        )

        comparison = (
            self.create_static_temporal_comparison(
                results
            )
        )

        best_models = self.create_best_models_table(
            results
        )

        self._save_table_outputs(
            summary=summary,
            comparison=comparison,
            best_models=best_models,
        )

        generated_files = {
            "model_comparison_csv": (
                self.output_directory
                / "model_comparison_table.csv"
            ),
            "static_temporal_csv": (
                self.output_directory
                / "static_vs_temporal_table.csv"
            ),
            "best_models_csv": (
                self.output_directory
                / "best_models_table.csv"
            ),
        }

        for metric in [
            "pr_auc",
            "f1",
            "recall",
            "balanced_accuracy",
        ]:
            generated_files[
                f"{metric}_comparison"
            ] = self.plot_metric_comparison(
                results,
                metric,
            )

        generated_files[
            "static_vs_temporal_pr_auc"
        ] = self.plot_static_vs_temporal(
            results,
            "pr_auc",
        )

        generated_files[
            "static_vs_temporal_f1"
        ] = self.plot_static_vs_temporal(
            results,
            "f1",
        )

        generated_files[
            "confusion_counts"
        ] = self.plot_confusion_counts(
            results
        )

        logger.info(
            "Experiment reports saved to: %s",
            self.output_directory,
        )

        logger.info("=" * 70)
        logger.info("Experiment Reporter Finished")
        logger.info("=" * 70)

        return generated_files