from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class CrossValidationReporter:
    """
    Aggregate individual repeated cross-validation summary files
    into dissertation-ready consolidated tables.

    Input files are produced by CrossValidator and follow the form:

        <dataset>_<feature_set>_<model>_cv_summary.csv

    Main output:

        cv_summary.csv
    """

    REQUIRED_COLUMNS = {
        "dataset_name",
        "feature_set",
        "model_name",
        "metric",
        "n_folds",
        "mean",
        "std",
        "min",
        "max",
        "ci_95_lower",
        "ci_95_upper",
    }

    MAIN_METRICS = [
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
    ]

    def __init__(
        self,
        input_directory: str | Path | None = None,
        output_filename: str | None = None,
    ) -> None:
        configured_directory = (
            input_directory
            if input_directory is not None
            else Config.get(
                "cross_validation.output_directory",
                "data/reports/cross_validation",
            )
        )

        self.input_directory = Path(
            configured_directory
        )

        self.output_filename = str(
            output_filename
            if output_filename is not None
            else Config.get(
                "cross_validation.summary_file",
                "cv_summary.csv",
            )
        )

        self.output_path = (
            self.input_directory
            / self.output_filename
        )

    def discover_summary_files(
        self,
    ) -> list[Path]:
        """
        Find individual CrossValidator summary files.

        The consolidated cv_summary.csv file is explicitly excluded
        so repeated runs do not read their own previous output.
        """

        if not self.input_directory.exists():
            raise FileNotFoundError(
                "Cross-validation output directory was not found: "
                f"{self.input_directory}"
            )

        files = sorted(
            path
            for path in self.input_directory.glob(
                "*_cv_summary.csv"
            )
            if path.resolve()
            != self.output_path.resolve()
        )

        if not files:
            raise FileNotFoundError(
                "No individual cross-validation summary files "
                f"were found in {self.input_directory}"
            )

        return files

    def _validate_summary_file(
        self,
        dataframe: pd.DataFrame,
        source_path: Path,
    ) -> None:
        """
        Validate one individual cross-validation summary file.
        """

        if dataframe.empty:
            raise ValueError(
                "Cross-validation summary file is empty: "
                f"{source_path}"
            )

        missing_columns = (
            self.REQUIRED_COLUMNS
            - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Cross-validation summary file "
                f"{source_path} is missing columns: "
                f"{sorted(missing_columns)}"
            )

        duplicated_metrics = dataframe.duplicated(
            subset=[
                "dataset_name",
                "feature_set",
                "model_name",
                "metric",
            ],
            keep=False,
        )

        if duplicated_metrics.any():
            raise ValueError(
                "Cross-validation summary file contains duplicated "
                f"metric rows: {source_path}"
            )

    def load_summaries(
        self,
    ) -> pd.DataFrame:
        """
        Load and combine every individual CV summary file.
        """

        summary_files = self.discover_summary_files()

        frames: list[pd.DataFrame] = []

        for summary_path in summary_files:
            dataframe = pd.read_csv(
                summary_path
            )

            self._validate_summary_file(
                dataframe,
                summary_path,
            )

            dataframe = dataframe.copy()

            dataframe["source_file"] = (
                summary_path.name
            )

            frames.append(
                dataframe
            )

        combined = pd.concat(
            frames,
            ignore_index=True,
        )

        numeric_columns = [
            "n_folds",
            "mean",
            "std",
            "min",
            "max",
            "ci_95_lower",
            "ci_95_upper",
        ]

        for column in numeric_columns:
            combined[column] = pd.to_numeric(
                combined[column],
                errors="raise",
            )

        duplicate_rows = combined.duplicated(
            subset=[
                "dataset_name",
                "feature_set",
                "model_name",
                "metric",
            ],
            keep=False,
        )

        if duplicate_rows.any():
            duplicates = combined.loc[
                duplicate_rows,
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                    "metric",
                    "source_file",
                ],
            ]

            raise ValueError(
                "Duplicate cross-validation results were found "
                "across summary files:\n"
                f"{duplicates.to_string(index=False)}"
            )

        return (
            combined
            .sort_values(
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                    "metric",
                ]
            )
            .reset_index(drop=True)
        )

    def create_wide_summary(
        self,
        combined: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create one dissertation-friendly row per experiment.

        Resulting columns include values such as:

            pr_auc_mean
            pr_auc_std
            pr_auc_ci_95_lower
            pr_auc_ci_95_upper
        """

        selected = combined[
            combined["metric"].isin(
                self.MAIN_METRICS
            )
        ].copy()

        if selected.empty:
            raise ValueError(
                "No supported main metrics were found in the "
                "cross-validation summaries."
            )

        index_columns = [
            "dataset_name",
            "feature_set",
            "model_name",
            "n_folds",
        ]

        value_columns = [
            "mean",
            "std",
            "min",
            "max",
            "ci_95_lower",
            "ci_95_upper",
        ]

        wide = selected.pivot(
            index=index_columns,
            columns="metric",
            values=value_columns,
        )

        wide.columns = [
            f"{metric}_{statistic}"
            for statistic, metric in wide.columns
        ]

        wide = (
            wide
            .reset_index()
            .sort_values(
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                ]
            )
            .reset_index(drop=True)
        )

        metric_columns = [
            column
            for column in wide.columns
            if column not in index_columns
        ]

        wide[metric_columns] = (
            wide[metric_columns]
            .round(6)
        )

        return wide

    def create_primary_metric_table(
        self,
        combined: pd.DataFrame,
        primary_metric: str = "pr_auc",
    ) -> pd.DataFrame:
        """
        Create a compact table for the primary dissertation metric.
        """

        primary_rows = combined[
            combined["metric"]
            == primary_metric
        ].copy()

        if primary_rows.empty:
            raise ValueError(
                "Primary cross-validation metric was not found: "
                f"{primary_metric}"
            )

        columns = [
            "dataset_name",
            "feature_set",
            "model_name",
            "n_folds",
            "mean",
            "std",
            "min",
            "max",
            "ci_95_lower",
            "ci_95_upper",
        ]

        result = primary_rows[
            columns
        ].copy()

        numeric_columns = [
            "mean",
            "std",
            "min",
            "max",
            "ci_95_lower",
            "ci_95_upper",
        ]

        result[numeric_columns] = (
            result[numeric_columns]
            .round(6)
        )

        return (
            result
            .sort_values(
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                ]
            )
            .reset_index(drop=True)
        )

    def save_reports(
        self,
        combined: pd.DataFrame,
        wide_summary: pd.DataFrame,
        primary_metric_table: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Save long-format, wide-format and primary-metric tables.
        """

        self.input_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        combined_path = self.output_path

        wide_path = (
            self.input_directory
            / "cv_summary_wide.csv"
        )

        primary_path = (
            self.input_directory
            / "cv_pr_auc_summary.csv"
        )

        combined.to_csv(
            combined_path,
            index=False,
        )

        wide_summary.to_csv(
            wide_path,
            index=False,
        )

        primary_metric_table.to_csv(
            primary_path,
            index=False,
        )

        logger.info(
            "Saved consolidated CV summary to: %s",
            combined_path,
        )

        logger.info(
            "Saved wide CV summary to: %s",
            wide_path,
        )

        logger.info(
            "Saved PR-AUC CV summary to: %s",
            primary_path,
        )

        return {
            "combined_summary": combined_path,
            "wide_summary": wide_path,
            "pr_auc_summary": primary_path,
        }

    def run(
        self,
    ) -> dict[str, Path]:
        """
        Generate all consolidated cross-validation reports.
        """

        logger.info("=" * 70)
        logger.info("Cross-Validation Reporter Started")
        logger.info("=" * 70)

        combined = self.load_summaries()

        logger.info(
            "Loaded %d metric rows covering %d experiments.",
            len(combined),
            combined[
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                ]
            ]
            .drop_duplicates()
            .shape[0],
        )

        wide_summary = self.create_wide_summary(
            combined
        )

        primary_metric_table = (
            self.create_primary_metric_table(
                combined,
                primary_metric="pr_auc",
            )
        )

        generated_files = self.save_reports(
            combined=combined,
            wide_summary=wide_summary,
            primary_metric_table=primary_metric_table,
        )

        logger.info("=" * 70)
        logger.info("Cross-Validation Reporter Finished")
        logger.info("=" * 70)

        return generated_files