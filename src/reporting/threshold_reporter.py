from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ThresholdReporter:
    """
    Consolidate threshold-optimization outputs into
    dissertation-ready tables and figures.

    Expected input pairs:

        *_selected_threshold.csv
        *_threshold_comparison.csv

    Generated outputs:

        threshold_summary.csv
        threshold_summary.md
        threshold_f1_improvement.png
    """

    REQUIRED_COMPARISON_COLUMNS = {
        "threshold_type",
        "threshold",
        "test_samples",
        "actual_positive",
        "predicted_positive",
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
        "utility",
    }

    REQUIRED_SELECTED_COLUMNS = {
        "threshold",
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
                "threshold_optimization.output_directory",
                "data/reports/threshold_optimization",
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                "threshold_optimization.reporter.output_directory",
                "data/reports/threshold_optimization/reporter",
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
                "threshold_optimization.reporter.image_format",
                "png",
            )
        ).lower()

        self.dpi = int(
            Config.get(
                "threshold_optimization.reporter.dpi",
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
                "Unsupported threshold-report image format: "
                f"'{self.image_format}'."
            )

    @staticmethod
    def _display_name(
        base_name: str,
    ) -> str:
        """
        Convert a filename identifier into a readable label.
        """

        return re.sub(
            r"_+",
            " ",
            base_name,
        ).strip().title()

    def discover_comparison_files(
        self,
    ) -> list[Path]:
        """
        Discover all individual threshold comparison files.
        """

        if not self.input_directory.exists():
            raise FileNotFoundError(
                "Threshold-optimization directory was not found: "
                f"{self.input_directory}"
            )

        files = sorted(
            self.input_directory.glob(
                "*_threshold_comparison.csv"
            )
        )

        if not files:
            raise FileNotFoundError(
                "No threshold comparison files were found in: "
                f"{self.input_directory}"
            )

        return files

    @staticmethod
    def _selected_path_from_comparison(
        comparison_path: Path,
    ) -> Path:
        """
        Derive the selected-threshold filename from a comparison
        filename.
        """

        suffix = "_threshold_comparison.csv"

        if not comparison_path.name.endswith(
            suffix
        ):
            raise ValueError(
                "Unexpected threshold comparison filename: "
                f"{comparison_path.name}"
            )

        base_name = comparison_path.name[
            :-len(suffix)
        ]

        return comparison_path.with_name(
            f"{base_name}_selected_threshold.csv"
        )

    @staticmethod
    def _experiment_base_name(
        comparison_path: Path,
    ) -> str:
        suffix = "_threshold_comparison.csv"

        return comparison_path.name[
            :-len(suffix)
        ]

    def _validate_comparison(
        self,
        dataframe: pd.DataFrame,
        source_path: Path,
    ) -> None:
        if dataframe.empty:
            raise ValueError(
                "Threshold comparison file is empty: "
                f"{source_path}"
            )

        missing_columns = (
            self.REQUIRED_COMPARISON_COLUMNS
            - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Threshold comparison file is missing columns "
                f"{sorted(missing_columns)}: {source_path}"
            )

        threshold_types = set(
            dataframe["threshold_type"]
            .astype(str)
            .str.lower()
            .tolist()
        )

        if threshold_types != {
            "default",
            "optimized",
        }:
            raise ValueError(
                "Threshold comparison must contain exactly one "
                "default and one optimized row. Found: "
                f"{sorted(threshold_types)} in {source_path}"
            )

        duplicate_types = dataframe[
            "threshold_type"
        ].astype(str).str.lower().duplicated()

        if duplicate_types.any():
            raise ValueError(
                "Threshold comparison contains duplicate "
                f"threshold_type rows: {source_path}"
            )

    def _validate_selected(
        self,
        dataframe: pd.DataFrame,
        source_path: Path,
    ) -> None:
        if dataframe.empty:
            raise ValueError(
                "Selected-threshold file is empty: "
                f"{source_path}"
            )

        missing_columns = (
            self.REQUIRED_SELECTED_COLUMNS
            - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Selected-threshold file is missing columns "
                f"{sorted(missing_columns)}: {source_path}"
            )

        if len(dataframe) != 1:
            raise ValueError(
                "Selected-threshold file must contain exactly "
                f"one row: {source_path}"
            )

    @staticmethod
    def _parse_experiment_identity(
        base_name: str,
    ) -> tuple[str, str, str]:
        """
        Parse dataset, feature set and model from the generated
        filename.

        The model suffixes are known and therefore safely removed
        from the right-hand side.
        """

        model_suffixes = {
            "_logistic_regression": (
                "Logistic Regression"
            ),
            "_random_forest": (
                "Random Forest"
            ),
        }

        model_name: str | None = None
        remaining = base_name

        for suffix, display_name in (
            model_suffixes.items()
        ):
            if base_name.endswith(suffix):
                model_name = display_name
                remaining = base_name[
                    :-len(suffix)
                ]
                break

        if model_name is None:
            raise ValueError(
                "Unable to identify model from threshold result "
                f"filename: {base_name}"
            )

        feature_sets = {
            "static",
            "temporal",
            "lexical",
            "combined",
        }

        feature_set: str | None = None
        dataset_key: str | None = None

        for candidate in feature_sets:
            suffix = f"_{candidate}"

            if remaining.endswith(suffix):
                feature_set = candidate
                dataset_key = remaining[
                    :-len(suffix)
                ]
                break

        if not feature_set or not dataset_key:
            raise ValueError(
                "Unable to identify dataset and feature set from "
                f"threshold result filename: {base_name}"
            )

        return (
            dataset_key,
            feature_set,
            model_name,
        )

    @staticmethod
    def _dataset_display_name(
        dataset_key: str,
    ) -> str:
        known_names = {
            "abcd": "ABCD",
            "multiwoz_2_4": "MultiWOZ 2.4",
            "multiwoz24": "MultiWOZ 2.4",
            "taskmaster_tm1_tm4": (
                "Taskmaster TM1-TM4"
            ),
            "taskmaster": "Taskmaster TM1-TM4",
        }

        return known_names.get(
            dataset_key,
            ThresholdReporter._display_name(
                dataset_key
            ),
        )

    def load_results(
        self,
    ) -> pd.DataFrame:
        """
        Load and consolidate all threshold experiment outputs.
        """

        rows: list[dict] = []

        for comparison_path in (
            self.discover_comparison_files()
        ):
            selected_path = (
                self._selected_path_from_comparison(
                    comparison_path
                )
            )

            if not selected_path.exists():
                raise FileNotFoundError(
                    "Matching selected-threshold file was not "
                    f"found: {selected_path}"
                )

            comparison = pd.read_csv(
                comparison_path
            )

            selected = pd.read_csv(
                selected_path
            )

            self._validate_comparison(
                comparison,
                comparison_path,
            )

            self._validate_selected(
                selected,
                selected_path,
            )

            base_name = self._experiment_base_name(
                comparison_path
            )

            (
                dataset_key,
                feature_set,
                model_name,
            ) = self._parse_experiment_identity(
                base_name
            )

            comparison = comparison.copy()

            comparison["threshold_type"] = (
                comparison["threshold_type"]
                .astype(str)
                .str.lower()
            )

            default_row = comparison[
                comparison["threshold_type"]
                == "default"
            ].iloc[0]

            optimized_row = comparison[
                comparison["threshold_type"]
                == "optimized"
            ].iloc[0]

            selected_threshold = float(
                selected.iloc[0]["threshold"]
            )

            if not (
                0.0
                <= selected_threshold
                <= 1.0
            ):
                raise ValueError(
                    "Selected threshold must be between 0 and 1 "
                    f"in {selected_path}."
                )

            optimized_threshold = float(
                optimized_row["threshold"]
            )

            if not pd.Series(
                [
                    selected_threshold,
                    optimized_threshold,
                ]
            ).round(12).nunique() == 1:
                raise ValueError(
                    "Selected threshold does not match optimized "
                    f"comparison threshold for {base_name}."
                )

            row = {
                "dataset_key": dataset_key,
                "dataset_name": (
                    self._dataset_display_name(
                        dataset_key
                    )
                ),
                "feature_set": feature_set,
                "model_name": model_name,
                "test_samples": int(
                    default_row["test_samples"]
                ),
                "actual_positive": int(
                    default_row[
                        "actual_positive"
                    ]
                ),
                "default_threshold": float(
                    default_row["threshold"]
                ),
                "optimized_threshold": (
                    selected_threshold
                ),
                "default_precision": float(
                    default_row["precision"]
                ),
                "optimized_precision": float(
                    optimized_row["precision"]
                ),
                "precision_change": float(
                    optimized_row["precision"]
                    - default_row["precision"]
                ),
                "default_recall": float(
                    default_row["recall"]
                ),
                "optimized_recall": float(
                    optimized_row["recall"]
                ),
                "recall_change": float(
                    optimized_row["recall"]
                    - default_row["recall"]
                ),
                "default_f1": float(
                    default_row["f1"]
                ),
                "optimized_f1": float(
                    optimized_row["f1"]
                ),
                "f1_change": float(
                    optimized_row["f1"]
                    - default_row["f1"]
                ),
                "default_balanced_accuracy": float(
                    default_row[
                        "balanced_accuracy"
                    ]
                ),
                "optimized_balanced_accuracy": float(
                    optimized_row[
                        "balanced_accuracy"
                    ]
                ),
                "balanced_accuracy_change": float(
                    optimized_row[
                        "balanced_accuracy"
                    ]
                    - default_row[
                        "balanced_accuracy"
                    ]
                ),
                "default_specificity": float(
                    default_row["specificity"]
                ),
                "optimized_specificity": float(
                    optimized_row["specificity"]
                ),
                "default_utility": float(
                    default_row["utility"]
                ),
                "optimized_utility": float(
                    optimized_row["utility"]
                ),
                "utility_change": float(
                    optimized_row["utility"]
                    - default_row["utility"]
                ),
                "default_true_positive": int(
                    default_row["true_positive"]
                ),
                "optimized_true_positive": int(
                    optimized_row["true_positive"]
                ),
                "default_false_positive": int(
                    default_row["false_positive"]
                ),
                "optimized_false_positive": int(
                    optimized_row["false_positive"]
                ),
                "default_false_negative": int(
                    default_row["false_negative"]
                ),
                "optimized_false_negative": int(
                    optimized_row["false_negative"]
                ),
                "comparison_source": (
                    comparison_path.name
                ),
                "selected_source": (
                    selected_path.name
                ),
            }

            if row["default_f1"] > 0:
                row["f1_relative_change_percent"] = (
                    row["f1_change"]
                    / row["default_f1"]
                    * 100.0
                )
            elif row["optimized_f1"] > 0:
                row[
                    "f1_relative_change_percent"
                ] = pd.NA
            else:
                row[
                    "f1_relative_change_percent"
                ] = 0.0

            rows.append(row)

        results = pd.DataFrame(
            rows
        )

        if results.empty:
            raise ValueError(
                "No threshold report rows were generated."
            )

        duplicate_experiments = (
            results.duplicated(
                subset=[
                    "dataset_key",
                    "feature_set",
                    "model_name",
                ],
                keep=False,
            )
        )

        if duplicate_experiments.any():
            raise ValueError(
                "Duplicate threshold experiments were found:\n"
                f"{results.loc[duplicate_experiments].to_string(index=False)}"
            )

        return (
            results
            .sort_values(
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                ]
            )
            .reset_index(drop=True)
        )

    @staticmethod
    def create_dissertation_table(
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create a compact dissertation-ready summary.
        """

        columns = [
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

        table = results[
            columns
        ].copy()

        numeric_columns = [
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
        ]

        table[numeric_columns] = (
            table[numeric_columns]
            .round(6)
        )

        return table

    @staticmethod
    def _save_markdown(
        dataframe: pd.DataFrame,
        output_path: Path,
    ) -> None:
        markdown = (
            "# Threshold Optimization Summary\n\n"
            + dataframe.to_markdown(
                index=False
            )
            + "\n"
        )

        output_path.write_text(
            markdown,
            encoding="utf-8",
        )

    def plot_f1_improvement(
        self,
        summary: pd.DataFrame,
    ) -> Path:
        """
        Plot absolute test-set F1 change after optimization.
        """

        plot_data = summary.copy()

        plot_data["experiment"] = (
            plot_data["dataset_name"]
            + "\n"
            + plot_data["feature_set"]
            .str.title()
            + " — "
            + plot_data["model_name"]
        )

        plot_data = plot_data.sort_values(
            "f1_change",
            ascending=True,
        )

        figure, axis = plt.subplots(
            figsize=(11, 7)
        )

        axis.barh(
            plot_data["experiment"],
            plot_data["f1_change"],
        )

        axis.axvline(
            0.0,
            linewidth=1,
        )

        axis.set_title(
            "F1 Change After Threshold Optimization"
        )

        axis.set_xlabel(
            "Optimized F1 − Default F1"
        )

        axis.set_ylabel(
            "Dataset, feature set and model"
        )

        axis.grid(
            axis="x",
            alpha=0.3,
        )

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "threshold_f1_improvement."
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

    def plot_default_vs_optimized_f1(
        self,
        summary: pd.DataFrame,
    ) -> Path:
        """
        Compare default and optimized F1 values directly.
        """

        plot_data = summary.copy()

        plot_data["experiment"] = (
            plot_data["dataset_name"]
            + "\n"
            + plot_data["feature_set"]
            .str.title()
            + " — "
            + plot_data["model_name"]
        )

        comparison = (
            plot_data.set_index(
                "experiment"
            )[
                [
                    "default_f1",
                    "optimized_f1",
                ]
            ]
            .rename(
                columns={
                    "default_f1": "Default",
                    "optimized_f1": "Optimized",
                }
            )
        )

        axis = comparison.plot(
            kind="bar",
            figsize=(12, 7),
        )

        axis.set_title(
            "Default versus Optimized Threshold F1"
        )

        axis.set_xlabel(
            "Dataset, feature set and model"
        )

        axis.set_ylabel(
            "F1 score"
        )

        axis.set_ylim(
            bottom=0.0,
            top=1.05,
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
            title="Threshold"
        )

        figure = axis.get_figure()

        figure.tight_layout()

        output_path = (
            self.output_directory
            / (
                "threshold_default_vs_optimized_f1."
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
        dissertation_table: pd.DataFrame,
    ) -> dict[str, Path]:
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        complete_path = (
            self.output_directory
            / "threshold_summary_complete.csv"
        )

        table_path = (
            self.output_directory
            / "threshold_summary.csv"
        )

        markdown_path = (
            self.output_directory
            / "threshold_summary.md"
        )

        results.to_csv(
            complete_path,
            index=False,
        )

        dissertation_table.to_csv(
            table_path,
            index=False,
        )

        self._save_markdown(
            dissertation_table,
            markdown_path,
        )

        f1_improvement_path = (
            self.plot_f1_improvement(
                dissertation_table
            )
        )

        default_vs_optimized_path = (
            self.plot_default_vs_optimized_f1(
                dissertation_table
            )
        )

        logger.info(
            "Saved threshold reports to: %s",
            self.output_directory,
        )

        return {
            "complete_summary": complete_path,
            "dissertation_table": table_path,
            "markdown_table": markdown_path,
            "f1_improvement_plot": (
                f1_improvement_path
            ),
            "default_vs_optimized_plot": (
                default_vs_optimized_path
            ),
        }

    def run(
        self,
    ) -> dict[str, Path]:
        """
        Generate every consolidated threshold report.
        """

        logger.info("=" * 70)
        logger.info("Threshold Reporter Started")
        logger.info("=" * 70)

        results = self.load_results()

        logger.info(
            "Loaded %d threshold experiments.",
            len(results),
        )

        dissertation_table = (
            self.create_dissertation_table(
                results
            )
        )

        generated_files = self.save_reports(
            results=results,
            dissertation_table=dissertation_table,
        )

        logger.info("=" * 70)
        logger.info("Threshold Reporter Finished")
        logger.info("=" * 70)

        return generated_files