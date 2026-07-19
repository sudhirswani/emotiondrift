from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.training_dataset_analyzer import (
    TrainingDatasetAnalyzer,
)
from src.evaluation.model_evaluator import ModelEvaluator
from src.training.trainer import Trainer
from src.utils.config import Config
from src.utils.logger import Logger
from src.evaluation.cross_validator import CrossValidator
from src.experiments.model_archive import (
    ExperimentModelArchive,
)


logger = Logger.get_logger(__name__)


class ExperimentManager:
    """
    Run dataset and feature-set combinations using the existing Trainer.

    One Trainer run evaluates both:

        - Logistic Regression
        - Random Forest

    Results are consolidated into one CSV file for dissertation
    analysis and plotting.
    """

    MODEL_CONFIG_NAMES = {
        "Logistic Regression": "logistic_regression",
        "Random Forest": "random_forest",
    }

    REQUIRED_METRICS = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    )

    def __init__(self) -> None:
        self.feature_sets = list(
            Config.get(
                "experiments.feature_sets",
                [
                    "static",
                    "temporal",
                    "lexical",
                    "combined",
                ],
            )
        )

        self.datasets = dict(
            Config.get(
                "experiments.datasets",
                {},
            )
        )

        self.output_directory = Path(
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
            self.output_directory
            / results_filename
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate experiment settings before any training starts.
        """

        if not self.datasets:
            raise ValueError(
                "No datasets are configured under "
                "'experiments.datasets'."
            )

        if not self.feature_sets:
            raise ValueError(
                "No feature sets are configured under "
                "'experiments.feature_sets'."
            )

        invalid_feature_sets = [
            feature_set
            for feature_set in self.feature_sets
            if feature_set not in Trainer.VALID_FEATURE_SETS
        ]

        if invalid_feature_sets:
            raise ValueError(
                "Unsupported experiment feature sets: "
                f"{invalid_feature_sets}. Expected values: "
                f"{sorted(Trainer.VALID_FEATURE_SETS)}"
            )

    @staticmethod
    def _safe_name(value: str) -> str:
        """
        Convert a display value into a stable identifier.
        """

        return (
            value.strip()
            .lower()
            .replace(" ", "_")
            .replace(".", "_")
            .replace("+", "_plus_")
            .replace("/", "_")
            .replace("-", "_")
        )

    def _enabled_datasets(
        self,
    ) -> list[tuple[str, dict[str, Any]]]:
        """
        Return enabled dataset configurations.
        """

        enabled = []

        for dataset_key, settings in self.datasets.items():
            if not bool(settings.get("enabled", True)):
                logger.info(
                    "Skipping disabled experiment dataset: %s",
                    dataset_key,
                )
                continue

            enabled.append(
                (
                    dataset_key,
                    settings,
                )
            )

        if not enabled:
            raise ValueError(
                "All configured experiment datasets are disabled."
            )

        return enabled

    @staticmethod
    def _resolve_dataset_path(
        configured_path: str | Path,
    ) -> Path:
        """
        Resolve a configured dataset path relative to project root.
        """

        path = Path(configured_path)

        if path.is_absolute():
            return path

        project_root = Path(
            __file__
        ).resolve().parents[2]

        return project_root / path

    def _build_trainer(
        self,
        dataset_path: Path,
        dataset_name: str,
        feature_set: str,
    ) -> Trainer:
        """
        Create a Trainer configured for one experiment.
        """

        experiment_name = (
            f"{dataset_name}__{feature_set}"
        )

        trainer = Trainer(
            dataset_path=dataset_path,
            dataset_name=dataset_name,
        )

        trainer.log_mlflow_model = bool(
            Config.get(
                "experiments.log_models",
                False,
            )
        )

        # The feature-set capability was added to Trainer in the
        # previous framework change.
        trainer.feature_set = feature_set

        # Prevent evaluation JSON files from different feature sets
        # overwriting each other.
        trainer.model_evaluator = ModelEvaluator(
            dataset_name=experiment_name,
        )

        trainer.dataset_analyzer = (
            TrainingDatasetAnalyzer(
                target_column=Trainer.TARGET_COLUMN,
                dataset_name=experiment_name,
            )
        )

        return trainer

    @staticmethod
    def _result_rows(
        dataset_key: str,
        dataset_name: str,
        dataset_path: Path,
        feature_set: str,
        training_result: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Convert Trainer output into flat CSV rows.
        """

        rows: list[dict[str, Any]] = []

        evaluation_results = training_result[
            "evaluation_results"
        ]

        for model_name, report in evaluation_results.items():
            metrics = report["metrics"]
            matrix = metrics["confusion_matrix"]

            row = {
                "run_timestamp": datetime.now().isoformat(),
                "dataset_key": dataset_key,
                "dataset_name": dataset_name,
                "dataset_path": str(dataset_path),
                "feature_set": feature_set,
                "model_name": model_name,
                "test_samples": report["test_samples"],
                "actual_negative": (
                    ExperimentManager._distribution_count(
                        report["actual_distribution"],
                        0,
                    )
                ),
                "actual_positive": (
                    ExperimentManager._distribution_count(
                        report["actual_distribution"],
                        1,
                    )
                ),
                "predicted_negative": (
                    ExperimentManager._distribution_count(
                        report["predicted_distribution"],
                        0,
                    )
                ),
                "predicted_positive": (
                    ExperimentManager._distribution_count(
                        report["predicted_distribution"],
                        1,
                    )
                ),
                "true_negative": matrix["true_negative"],
                "false_positive": matrix["false_positive"],
                "false_negative": matrix["false_negative"],
                "true_positive": matrix["true_positive"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": (
                    metrics["balanced_accuracy"]
                ),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "specificity": metrics["specificity"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "is_best_model": (
                    model_name
                    == training_result["best_model_name"]
                ),
                "best_metric": (
                    training_result["best_metric"]
                ),
                "best_score": (
                    training_result["best_score"]
                ),
            }

            rows.append(row)

        return rows

    def _save_results(
        self,
        rows: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Save all experiment results as one CSV.
        """

        if not rows:
            raise ValueError(
                "No experiment results were generated."
            )

        results_df = pd.DataFrame(rows)

        sort_columns = [
            "dataset_key",
            "feature_set",
            "model_name",
        ]

        results_df = (
            results_df
            .sort_values(sort_columns)
            .reset_index(drop=True)
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        results_df.to_csv(
            self.results_path,
            index=False,
        )

        logger.info(
            "Saved %d experiment result rows to %s",
            len(results_df),
            self.results_path,
        )

        return results_df

    def _archive_models(
        self,
        training_result: dict[str, Any],
        dataset_key: str,
        dataset_name: str,
        feature_set: str,
    ) -> None:
        """
        Archive trained experiment models and metadata when enabled.
        """

        save_models = bool(
            Config.get(
                "experiments.save_models",
                False,
            )
        )

        if not save_models:
            logger.info(
                "Experiment model archiving is disabled."
            )
            return

        models = training_result.get("models")
        features = training_result.get("features")
        target = training_result.get("target")
        evaluation_results = training_result.get(
            "evaluation_results",
            {},
        )

        if models is None or features is None or target is None:
            raise ValueError(
                "Trainer result is missing models, features, or target "
                "required for model archiving."
            )

        archive = ExperimentModelArchive()

        training_samples = int(len(target))
        positive_samples = int((target == 1).sum())
        negative_samples = int((target == 0).sum())
        feature_columns = features.columns.tolist()

        for model_name, model in models.items():
            report = evaluation_results.get(
                model_name,
                {},
            )

            metrics = report.get(
                "metrics",
                {},
            )

            archive.save(
                model=model,
                dataset_key=dataset_key,
                dataset_name=dataset_name,
                feature_set=feature_set,
                model_name=model_name,
                feature_columns=feature_columns,
                training_samples=training_samples,
                positive_samples=positive_samples,
                negative_samples=negative_samples,
                metrics=metrics,
                overwrite=True,
            )

    def run(self) -> pd.DataFrame:
        """
        Execute every enabled dataset × feature-set combination.
        """

        logger.info("=" * 70)
        logger.info("Research Experiment Manager Started")
        logger.info("=" * 70)

        all_rows: list[dict[str, Any]] = []

        enabled_datasets = self._enabled_datasets()

        total_training_runs = (
            len(enabled_datasets)
            * len(self.feature_sets)
        )

        current_run = 0

        for dataset_key, settings in enabled_datasets:
            dataset_name = str(
                settings.get(
                    "display_name",
                    dataset_key,
                )
            )

            configured_path = settings.get("path")

            if not configured_path:
                raise ValueError(
                    f"Dataset '{dataset_key}' has no configured path."
                )

            dataset_path = self._resolve_dataset_path(
                configured_path
            )

            if not dataset_path.exists():
                raise FileNotFoundError(
                    f"Experiment dataset does not exist: "
                    f"{dataset_path}"
                )

            for feature_set in self.feature_sets:
                current_run += 1

                logger.info("=" * 70)
                logger.info(
                    "Experiment %d/%d",
                    current_run,
                    total_training_runs,
                )
                logger.info(
                    "Dataset    : %s",
                    dataset_name,
                )
                logger.info(
                    "Feature set: %s",
                    feature_set,
                )
                logger.info("=" * 70)

                trainer = self._build_trainer(
                    dataset_path=dataset_path,
                    dataset_name=dataset_name,
                    feature_set=feature_set,
                )

                try:
                    training_result = trainer.train()

                    self._archive_models(
                        training_result=training_result,
                        dataset_key=dataset_key,
                        dataset_name=dataset_name,
                        feature_set=feature_set,
                    )

                    self._run_cross_validation(
                        training_result=training_result,
                        dataset_name=dataset_name,
                        feature_set=feature_set,
                    )

                    rows = self._result_rows(
                        dataset_key=dataset_key,
                        dataset_name=dataset_name,
                        dataset_path=dataset_path,
                        feature_set=feature_set,
                        training_result=training_result,
                    )

                    all_rows.extend(rows)

                except Exception:
                    logger.exception(
                        "Experiment failed for dataset=%s, "
                        "feature_set=%s",
                        dataset_key,
                        feature_set,
                    )
                    raise

        results_df = self._save_results(
            all_rows
        )

        logger.info("=" * 70)
        logger.info("Research Experiment Manager Finished")
        logger.info(
            "Completed %d training runs and %d model evaluations.",
            total_training_runs,
            len(results_df),
        )
        logger.info("=" * 70)

        return results_df
    
    @staticmethod
    def _distribution_count(
        distribution: dict,
        label: int,
    ) -> int:
        """
        Read a class count regardless of whether JSON-style string
        keys or integer keys are used.
        """

        return int(
            distribution.get(
                str(label),
                distribution.get(label, 0),
            )
        )
    
    def _cross_validation_enabled(self) -> bool:
        return bool(
            Config.get(
                "cross_validation.enabled",
                False,
            )
        )


    def _enabled_cross_validation_models(
        self,
    ) -> set[str]:
        configured_models = Config.get(
            "cross_validation.models",
            [
                "logistic_regression",
                "random_forest",
            ],
        )

        return {
            str(model_name).strip().lower()
            for model_name in configured_models
        }


    def _run_cross_validation(
        self,
        training_result: dict[str, Any],
        dataset_name: str,
        feature_set: str,
    ) -> None:
        """
        Run repeated stratified CV for configured classifiers.

        This uses the full prepared X and y returned by Trainer and
        does not alter the existing single train/test evaluation.
        """

        if not self._cross_validation_enabled():
            logger.info(
                "Cross-validation is disabled."
            )
            return

        models = training_result.get("models")
        X = training_result.get("features")
        y = training_result.get("target")

        if models is None or X is None or y is None:
            raise ValueError(
                "Trainer result is missing models, features, or target "
                "required for cross-validation."
            )

        enabled_models = (
            self._enabled_cross_validation_models()
        )

        validator = CrossValidator()

        for model_name, model in models.items():
            config_name = self.MODEL_CONFIG_NAMES.get(
                model_name
            )

            if config_name is None:
                logger.warning(
                    "No cross-validation config mapping exists for "
                    "model '%s'; skipping it.",
                    model_name,
                )
                continue

            if config_name not in enabled_models:
                logger.info(
                    "Skipping cross-validation model: %s",
                    model_name,
                )
                continue

            logger.info(
                "Running cross-validation for dataset=%s, "
                "feature_set=%s, model=%s",
                dataset_name,
                feature_set,
                model_name,
            )

            validator.evaluate(
                model=model,
                X=X,
                y=y,
                dataset_name=dataset_name,
                feature_set=feature_set,
                model_name=model_name,
                save_results=True,
            )