from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

from src.evaluation.threshold_optimizer import (
    ThresholdOptimizer,
)
from src.experiments.model_archive import (
    ExperimentModelArchive,
)
from src.training.trainer import Trainer
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class CrossDatasetRunner:
    """
    Evaluate archived models across conversational datasets.

    An archived model trained on a source dataset is applied
    directly to a different target dataset without retraining,
    fine-tuning, calibration, or feature adaptation.

    This measures zero-shot cross-dataset transfer.

    Evaluation can use:

        default threshold = 0.5

        source-optimized threshold selected previously using only
        the source dataset's training partition

    The target labels are used only for final evaluation.
    """

    TARGET_COLUMN = Trainer.TARGET_COLUMN

    VALID_THRESHOLD_MODES = {
        "default",
        "source_optimized",
        "both",
    }

    def __init__(self) -> None:
        self.selected_experiments = list(
            Config.get(
                "cross_dataset.experiments",
                [],
            )
        )

        self.dataset_settings = dict(
            Config.get(
                "experiments.datasets",
                {},
            )
        )

        self.threshold_mode = str(
            Config.get(
                "cross_dataset.threshold_mode",
                "both",
            )
        ).strip().lower()

        self.default_threshold = float(
            Config.get(
                "cross_dataset.default_threshold",
                0.5,
            )
        )

        self.threshold_directory = Path(
            Config.get(
                "threshold_optimization.output_directory",
                "data/reports/threshold_optimization",
            )
        )

        self.output_directory = Path(
            Config.get(
                "cross_dataset.output_directory",
                "data/reports/cross_dataset",
            )
        )

        self.results_filename = str(
            Config.get(
                "cross_dataset.results_file",
                "cross_dataset_results.csv",
            )
        )

        self.model_archive = ExperimentModelArchive()

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate the configured cross-dataset experiments.
        """

        if not self.selected_experiments:
            raise ValueError(
                "No cross-dataset experiments are configured "
                "under 'cross_dataset.experiments'."
            )

        if self.threshold_mode not in (
            self.VALID_THRESHOLD_MODES
        ):
            raise ValueError(
                "Unsupported cross-dataset threshold_mode: "
                f"'{self.threshold_mode}'. Expected one of "
                f"{sorted(self.VALID_THRESHOLD_MODES)}"
            )

        if not 0.0 <= self.default_threshold <= 1.0:
            raise ValueError(
                "cross_dataset.default_threshold must be "
                "between 0 and 1."
            )

        required_fields = {
            "source_dataset",
            "target_dataset",
            "feature_set",
            "model_name",
        }

        seen_experiments: set[
            tuple[str, str, str, str]
        ] = set()

        for index, experiment in enumerate(
            self.selected_experiments,
            start=1,
        ):
            missing_fields = (
                required_fields
                - set(experiment)
            )

            if missing_fields:
                raise ValueError(
                    "Cross-dataset experiment "
                    f"{index} is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            source_dataset = str(
                experiment["source_dataset"]
            )

            target_dataset = str(
                experiment["target_dataset"]
            )

            feature_set = str(
                experiment["feature_set"]
            )

            model_name = str(
                experiment["model_name"]
            )

            if source_dataset not in self.dataset_settings:
                raise ValueError(
                    "Unknown source dataset in cross-dataset "
                    f"experiment: '{source_dataset}'."
                )

            if target_dataset not in self.dataset_settings:
                raise ValueError(
                    "Unknown target dataset in cross-dataset "
                    f"experiment: '{target_dataset}'."
                )

            if source_dataset == target_dataset:
                raise ValueError(
                    "Cross-dataset evaluation requires different "
                    "source and target datasets. Found "
                    f"'{source_dataset}' for both."
                )

            experiment_key = (
                source_dataset,
                target_dataset,
                feature_set,
                model_name,
            )

            if experiment_key in seen_experiments:
                raise ValueError(
                    "Duplicate cross-dataset experiment: "
                    f"{experiment_key}"
                )

            seen_experiments.add(
                experiment_key
            )

    @staticmethod
    def _resolve_path(
        configured_path: str | Path,
    ) -> Path:
        """
        Resolve a path relative to the project root.
        """

        path = Path(
            configured_path
        )

        if path.is_absolute():
            return path

        project_root = Path(
            __file__
        ).resolve().parents[2]

        return project_root / path

    def _dataset_path(
        self,
        dataset_key: str,
    ) -> Path:
        """
        Return the prepared training-dataset path.
        """

        settings = self.dataset_settings[
            dataset_key
        ]

        configured_path = settings.get(
            "path"
        )

        if not configured_path:
            raise ValueError(
                f"Dataset '{dataset_key}' has no configured path."
            )

        dataset_path = self._resolve_path(
            configured_path
        )

        if not dataset_path.exists():
            raise FileNotFoundError(
                "Cross-dataset target file was not found: "
                f"{dataset_path}"
            )

        return dataset_path

    def _dataset_display_name(
        self,
        dataset_key: str,
    ) -> str:
        settings = self.dataset_settings[
            dataset_key
        ]

        return str(
            settings.get(
                "display_name",
                dataset_key,
            )
        )

    def _load_target_data(
        self,
        target_dataset: str,
        metadata: dict[str, Any],
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Load the target dataset using the exact feature schema
        stored in the source model metadata.
        """

        dataset_path = self._dataset_path(
            target_dataset
        )

        dataframe = pd.read_parquet(
            dataset_path
        )

        if self.TARGET_COLUMN not in dataframe.columns:
            raise ValueError(
                f"Target column '{self.TARGET_COLUMN}' was not "
                f"found in {dataset_path}."
            )

        feature_columns = list(
            metadata.get(
                "feature_columns",
                [],
            )
        )

        if not feature_columns:
            raise ValueError(
                "Source model metadata contains no "
                "feature_columns."
            )

        missing_features = [
            column
            for column in feature_columns
            if column not in dataframe.columns
        ]

        if missing_features:
            raise ValueError(
                f"Target dataset '{target_dataset}' does not "
                "contain all source-model features. Missing: "
                f"{missing_features}"
            )

        X_target = dataframe[
            feature_columns
        ].copy()

        y_target = dataframe[
            self.TARGET_COLUMN
        ].copy()

        if X_target.empty:
            raise ValueError(
                "Cross-dataset target feature data is empty."
            )

        if X_target.isna().any().any():
            missing_counts = (
                X_target.isna()
                .sum()
            )

            affected = missing_counts[
                missing_counts > 0
            ].to_dict()

            raise ValueError(
                "Cross-dataset target features contain missing "
                f"values: {affected}"
            )

        class_counts = (
            y_target.value_counts()
        )

        if set(class_counts.index.tolist()) != {
            0,
            1,
        }:
            raise ValueError(
                "Cross-dataset evaluation requires target "
                "classes 0 and 1. Found: "
                f"{class_counts.to_dict()}"
            )

        return X_target, y_target

    @staticmethod
    def _positive_probability(
        model: Any,
        X: pd.DataFrame,
    ) -> pd.Series:
        """
        Return positive-class probabilities from an archived
        classifier.
        """

        if not hasattr(
            model,
            "predict_proba",
        ):
            raise TypeError(
                "Cross-dataset evaluation requires a classifier "
                "implementing predict_proba()."
            )

        probabilities = model.predict_proba(
            X
        )

        classes = list(
            model.classes_
        )

        if 1 not in classes:
            raise ValueError(
                "The archived model does not contain positive "
                "class 1."
            )

        positive_index = classes.index(
            1
        )

        positive_probabilities = np.asarray(
            probabilities[
                :,
                positive_index,
            ],
            dtype=float,
        )

        if len(positive_probabilities) != len(X):
            raise RuntimeError(
                "The classifier returned an unexpected number "
                "of probabilities."
            )

        if not np.isfinite(
            positive_probabilities
        ).all():
            raise ValueError(
                "Cross-dataset probabilities contain non-finite "
                "values."
            )

        if (
            (positive_probabilities < 0.0)
            | (positive_probabilities > 1.0)
        ).any():
            raise ValueError(
                "Cross-dataset probabilities must be between "
                "0 and 1."
            )

        return pd.Series(
            positive_probabilities,
            index=X.index,
            dtype=float,
        )

    def _source_threshold_path(
        self,
        source_dataset: str,
        feature_set: str,
        model_name: str,
    ) -> Path:
        """
        Build the selected-threshold path produced by the
        threshold-optimization workflow.

        Threshold filenames use display dataset names rather than
        dataset configuration keys.
        """

        source_display_name = (
            self._dataset_display_name(
                source_dataset
            )
        )

        base_name = "_".join(
            [
                ThresholdOptimizer._safe_name(
                    source_display_name
                ),
                ThresholdOptimizer._safe_name(
                    feature_set
                ),
                ThresholdOptimizer._safe_name(
                    model_name
                ),
            ]
        )

        return (
            self.threshold_directory
            / f"{base_name}_selected_threshold.csv"
        )

    def _load_source_optimized_threshold(
        self,
        source_dataset: str,
        feature_set: str,
        model_name: str,
    ) -> float:
        """
        Load a threshold selected exclusively from the source
        dataset's training portion.
        """

        threshold_path = (
            self._source_threshold_path(
                source_dataset=source_dataset,
                feature_set=feature_set,
                model_name=model_name,
            )
        )

        if not threshold_path.exists():
            raise FileNotFoundError(
                "Source-optimized threshold was not found: "
                f"{threshold_path}. Run threshold optimization "
                "for this source experiment first."
            )

        threshold_data = pd.read_csv(
            threshold_path
        )

        if (
            threshold_data.empty
            or "threshold"
            not in threshold_data.columns
        ):
            raise ValueError(
                "Invalid source-optimized threshold file: "
                f"{threshold_path}"
            )

        if len(threshold_data) != 1:
            raise ValueError(
                "Source-optimized threshold file must contain "
                f"exactly one row: {threshold_path}"
            )

        threshold = float(
            threshold_data.iloc[0][
                "threshold"
            ]
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Source-optimized threshold must be between "
                f"0 and 1: {threshold_path}"
            )

        return threshold

    def _thresholds_for_experiment(
        self,
        source_dataset: str,
        feature_set: str,
        model_name: str,
    ) -> list[
        tuple[str, float]
    ]:
        """
        Return the thresholds required by the configured mode.
        """

        thresholds: list[
            tuple[str, float]
        ] = []

        if self.threshold_mode in {
            "default",
            "both",
        }:
            thresholds.append(
                (
                    "default",
                    self.default_threshold,
                )
            )

        if self.threshold_mode in {
            "source_optimized",
            "both",
        }:
            optimized_threshold = (
                self._load_source_optimized_threshold(
                    source_dataset=source_dataset,
                    feature_set=feature_set,
                    model_name=model_name,
                )
            )

            thresholds.append(
                (
                    "source_optimized",
                    optimized_threshold,
                )
            )

        return thresholds

    def _evaluate_threshold(
        self,
        y_true: pd.Series,
        y_score: pd.Series,
        threshold_type: str,
        threshold: float,
    ) -> dict[str, Any]:
        """
        Calculate threshold-dependent and ranking metrics.
        """

        metrics = (
            ThresholdOptimizer.calculate_metrics(
                y_true=y_true,
                y_score=y_score,
                threshold=threshold,
            )
        )

        metrics["threshold_type"] = (
            threshold_type
        )

        metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                y_score,
            )
        )

        metrics["pr_auc"] = float(
            average_precision_score(
                y_true,
                y_score,
            )
        )

        return metrics

    def run_experiment(
        self,
        source_dataset: str,
        target_dataset: str,
        feature_set: str,
        model_name: str,
    ) -> pd.DataFrame:
        """
        Run one zero-shot cross-dataset transfer experiment.
        """

        source_name = (
            self._dataset_display_name(
                source_dataset
            )
        )

        target_name = (
            self._dataset_display_name(
                target_dataset
            )
        )

        logger.info("=" * 70)
        logger.info("Cross-Dataset Generalization")
        logger.info("Source      : %s", source_name)
        logger.info("Target      : %s", target_name)
        logger.info("Feature set : %s", feature_set)
        logger.info("Model       : %s", model_name)
        logger.info("=" * 70)

        model = self.model_archive.load_model(
            dataset_key=source_dataset,
            feature_set=feature_set,
            model_name=model_name,
        )

        metadata = (
            self.model_archive.load_metadata(
                dataset_key=source_dataset,
                feature_set=feature_set,
                model_name=model_name,
            )
        )

        archived_feature_set = str(
            metadata.get(
                "feature_set",
                "",
            )
        )

        archived_model_name = str(
            metadata.get(
                "model_name",
                "",
            )
        )

        if archived_feature_set != feature_set:
            raise ValueError(
                "Archived model feature set does not match the "
                f"requested experiment: expected '{feature_set}', "
                f"found '{archived_feature_set}'."
            )

        if archived_model_name != model_name:
            raise ValueError(
                "Archived model name does not match the requested "
                f"experiment: expected '{model_name}', found "
                f"'{archived_model_name}'."
            )

        X_target, y_target = (
            self._load_target_data(
                target_dataset=target_dataset,
                metadata=metadata,
            )
        )

        scores = self._positive_probability(
            model,
            X_target,
        )

        thresholds = (
            self._thresholds_for_experiment(
                source_dataset=source_dataset,
                feature_set=feature_set,
                model_name=model_name,
            )
        )

        rows: list[
            dict[str, Any]
        ] = []

        for threshold_type, threshold in thresholds:
            metrics = self._evaluate_threshold(
                y_true=y_target,
                y_score=scores,
                threshold_type=threshold_type,
                threshold=threshold,
            )

            rows.append(
                {
                    "source_dataset_key": (
                        source_dataset
                    ),
                    "source_dataset_name": (
                        source_name
                    ),
                    "target_dataset_key": (
                        target_dataset
                    ),
                    "target_dataset_name": (
                        target_name
                    ),
                    "feature_set": feature_set,
                    "model_name": model_name,
                    "threshold_type": (
                        threshold_type
                    ),
                    "threshold": float(
                        threshold
                    ),
                    "source_training_samples": int(
                        metadata.get(
                            "training_samples",
                            0,
                        )
                    ),
                    "source_positive_samples": int(
                        metadata.get(
                            "positive_samples",
                            0,
                        )
                    ),
                    "source_feature_count": int(
                        metadata.get(
                            "feature_count",
                            X_target.shape[1],
                        )
                    ),
                    **{
                        key: value
                        for key, value in metrics.items()
                        if key not in {
                            "threshold",
                            "threshold_type",
                        }
                    },
                }
            )

        result = pd.DataFrame(
            rows
        )

        logger.info(
            "Evaluated %d target samples containing %d "
            "positives.",
            len(y_target),
            int((y_target == 1).sum()),
        )

        for row in result.itertuples(
            index=False
        ):
            logger.info(
                "Threshold=%s %.6f | Precision=%.6f "
                "Recall=%.6f F1=%.6f PR-AUC=%.6f",
                row.threshold_type,
                row.threshold,
                row.precision,
                row.recall,
                row.f1,
                row.pr_auc,
            )

        return result

    def save_results(
        self,
        results: pd.DataFrame,
    ) -> Path:
        """
        Save the consolidated cross-dataset result table.
        """

        if results.empty:
            raise ValueError(
                "Cannot save empty cross-dataset results."
            )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            self.output_directory
            / self.results_filename
        )

        results.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Saved cross-dataset results to: %s",
            output_path,
        )

        return output_path

    def run(
        self,
    ) -> tuple[
        pd.DataFrame,
        Path,
    ]:
        """
        Run every configured cross-dataset experiment.
        """

        logger.info("=" * 70)
        logger.info("Cross-Dataset Runner Started")
        logger.info("=" * 70)

        experiment_results: list[
            pd.DataFrame
        ] = []

        for experiment_number, experiment in enumerate(
            self.selected_experiments,
            start=1,
        ):
            source_dataset = str(
                experiment["source_dataset"]
            )

            target_dataset = str(
                experiment["target_dataset"]
            )

            feature_set = str(
                experiment["feature_set"]
            )

            model_name = str(
                experiment["model_name"]
            )

            logger.info(
                "Cross-dataset experiment %d/%d",
                experiment_number,
                len(self.selected_experiments),
            )

            result = self.run_experiment(
                source_dataset=source_dataset,
                target_dataset=target_dataset,
                feature_set=feature_set,
                model_name=model_name,
            )

            experiment_results.append(
                result
            )

        combined = pd.concat(
            experiment_results,
            ignore_index=True,
        )

        combined = combined.sort_values(
            [
                "feature_set",
                "model_name",
                "source_dataset_name",
                "target_dataset_name",
                "threshold_type",
            ]
        ).reset_index(
            drop=True
        )

        output_path = self.save_results(
            combined
        )

        logger.info("=" * 70)
        logger.info(
            "Cross-Dataset Runner Finished: "
            "%d configured experiments, %d result rows.",
            len(self.selected_experiments),
            len(combined),
        )
        logger.info("=" * 70)

        return combined, output_path