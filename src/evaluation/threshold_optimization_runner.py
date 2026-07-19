from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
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


class ThresholdOptimizationRunner:
    """
    Optimize decision thresholds for selected archived experiments.

    Methodology:

        Full prepared dataset
            ↓
        Stratified train/test split
            ↓
        Training portion only
            ↓
        Out-of-fold prediction probabilities
            ↓
        Threshold selection
            ↓
        Refit classifier on full training portion
            ↓
        Evaluate default and optimized thresholds on held-out test

    The held-out test set is never used for threshold selection.
    """

    TARGET_COLUMN = Trainer.TARGET_COLUMN

    def __init__(self) -> None:
        self.selected_experiments = list(
            Config.get(
                "threshold_optimization.experiments",
                [],
            )
        )

        self.dataset_settings = dict(
            Config.get(
                "experiments.datasets",
                {},
            )
        )

        self.test_size = float(
            Config.get(
                "training.test_size",
                0.20,
            )
        )

        self.random_state = int(
            Config.get(
                "training.random_state",
                42,
            )
        )

        self.validation_folds = int(
            Config.get(
                "threshold_optimization.validation_folds",
                5,
            )
        )

        self.model_archive = ExperimentModelArchive()

        self.optimizer = ThresholdOptimizer()

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate threshold-optimization experiment settings.
        """

        if not self.selected_experiments:
            raise ValueError(
                "No threshold-optimization experiments are configured "
                "under 'threshold_optimization.experiments'."
            )

        if not 0.0 < self.test_size < 1.0:
            raise ValueError(
                "training.test_size must be between 0 and 1."
            )

        if self.validation_folds < 2:
            raise ValueError(
                "threshold_optimization.validation_folds must be "
                "at least 2."
            )

        required_fields = {
            "dataset_key",
            "feature_set",
            "model_name",
        }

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
                    "Threshold-optimization experiment "
                    f"{index} is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            dataset_key = str(
                experiment["dataset_key"]
            )

            if dataset_key not in self.dataset_settings:
                raise ValueError(
                    "Threshold-optimization experiment references "
                    f"an unknown dataset: '{dataset_key}'."
                )

    @staticmethod
    def _resolve_path(
        configured_path: str | Path,
    ) -> Path:
        """
        Resolve a configured path relative to the project root.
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
        Return the prepared training dataset path.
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
                "Threshold-optimization dataset was not found: "
                f"{dataset_path}"
            )

        return dataset_path

    def _load_feature_data(
        self,
        dataset_path: Path,
        metadata: dict[str, Any],
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Load the exact feature columns expected by the archived model.
        """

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
                "Archived model metadata contains no feature_columns."
            )

        missing_features = [
            column
            for column in feature_columns
            if column not in dataframe.columns
        ]

        if missing_features:
            raise ValueError(
                "The threshold-optimization dataset is missing "
                f"archived model features: {missing_features}"
            )

        X = dataframe[
            feature_columns
        ].copy()

        y = dataframe[
            self.TARGET_COLUMN
        ].copy()

        if X.empty:
            raise ValueError(
                "Threshold-optimization feature data is empty."
            )

        if X.isna().any().any():
            raise ValueError(
                "Threshold-optimization features contain "
                "missing values."
            )

        class_counts = y.value_counts()

        if set(class_counts.index.tolist()) != {
            0,
            1,
        }:
            raise ValueError(
                "Threshold optimization requires binary target "
                f"classes 0 and 1. Found: "
                f"{class_counts.to_dict()}"
            )

        return X, y

    def _split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series,
    ]:
        """
        Reconstruct the same stratified train/test split as Trainer.
        """

        return train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

    @staticmethod
    def _positive_probability(
        model: Any,
        X: pd.DataFrame,
    ) -> np.ndarray:
        """
        Return positive-class probabilities from a fitted classifier.
        """

        if not hasattr(
            model,
            "predict_proba",
        ):
            raise TypeError(
                "Threshold optimization requires a classifier "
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
                "The fitted classifier does not contain "
                "positive class 1."
            )

        positive_index = classes.index(
            1
        )

        return probabilities[
            :,
            positive_index,
        ]

    def _validate_training_folds(
        self,
        y_train: pd.Series,
    ) -> None:
        """
        Confirm that each validation fold can contain positives.
        """

        positive_count = int(
            (y_train == 1).sum()
        )

        negative_count = int(
            (y_train == 0).sum()
        )

        minority_count = min(
            positive_count,
            negative_count,
        )

        if minority_count < self.validation_folds:
            raise ValueError(
                "The training portion contains only "
                f"{minority_count} minority-class samples, but "
                f"validation_folds is {self.validation_folds}. "
                "Reduce threshold_optimization.validation_folds."
            )

    def _out_of_fold_probabilities(
        self,
        model_template: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> pd.Series:
        """
        Generate one out-of-fold positive probability per
        training sample.
        """

        self._validate_training_folds(
            y_train
        )

        splitter = StratifiedKFold(
            n_splits=self.validation_folds,
            shuffle=True,
            random_state=self.random_state,
        )

        probabilities = pd.Series(
            index=y_train.index,
            dtype=float,
        )

        for fold_number, (
            fit_indices,
            validation_indices,
        ) in enumerate(
            splitter.split(
                X_train,
                y_train,
            ),
            start=1,
        ):
            fold_model = clone(
                model_template
            )

            X_fit = X_train.iloc[
                fit_indices
            ]

            y_fit = y_train.iloc[
                fit_indices
            ]

            X_validation = X_train.iloc[
                validation_indices
            ]

            fold_model.fit(
                X_fit,
                y_fit,
            )

            fold_probabilities = (
                self._positive_probability(
                    fold_model,
                    X_validation,
                )
            )

            validation_index = (
                X_validation.index
            )

            probabilities.loc[
                validation_index
            ] = fold_probabilities

            logger.info(
                "Threshold validation fold %d/%d completed.",
                fold_number,
                self.validation_folds,
            )

        if probabilities.isna().any():
            missing_count = int(
                probabilities.isna().sum()
            )

            raise RuntimeError(
                "Out-of-fold prediction generation left "
                f"{missing_count} samples without probabilities."
            )

        return probabilities.loc[
            y_train.index
        ]

    def run_experiment(
        self,
        dataset_key: str,
        feature_set: str,
        model_name: str,
    ) -> dict[str, Any]:
        """
        Run threshold optimization for one archived experiment.
        """

        dataset_settings = self.dataset_settings[
            dataset_key
        ]

        dataset_name = str(
            dataset_settings.get(
                "display_name",
                dataset_key,
            )
        )

        logger.info("=" * 70)
        logger.info("Threshold Optimization Experiment")
        logger.info("Dataset     : %s", dataset_name)
        logger.info("Feature set : %s", feature_set)
        logger.info("Model       : %s", model_name)
        logger.info("=" * 70)

        archived_model = (
            self.model_archive.load_model(
                dataset_key=dataset_key,
                feature_set=feature_set,
                model_name=model_name,
            )
        )

        metadata = (
            self.model_archive.load_metadata(
                dataset_key=dataset_key,
                feature_set=feature_set,
                model_name=model_name,
            )
        )

        dataset_path = self._dataset_path(
            dataset_key
        )

        X, y = self._load_feature_data(
            dataset_path=dataset_path,
            metadata=metadata,
        )

        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = self._split_data(
            X,
            y,
        )

        logger.info(
            "Training portion: %d samples, %d positives.",
            len(y_train),
            int((y_train == 1).sum()),
        )

        logger.info(
            "Held-out test: %d samples, %d positives.",
            len(y_test),
            int((y_test == 1).sum()),
        )

        validation_probabilities = (
            self._out_of_fold_probabilities(
                model_template=archived_model,
                X_train=X_train,
                y_train=y_train,
            )
        )

        (
            optimized_threshold,
            validation_table,
            selected_threshold,
        ) = self.optimizer.optimize(
            y_true=y_train,
            y_score=validation_probabilities,
        )

        final_model = clone(
            archived_model
        )

        final_model.fit(
            X_train,
            y_train,
        )

        test_probabilities = pd.Series(
            self._positive_probability(
                final_model,
                X_test,
            ),
            index=y_test.index,
            dtype=float,
        )

        test_comparison = (
            self.optimizer.compare_thresholds(
                y_true=y_test,
                y_score=test_probabilities,
                optimized_threshold=(
                    optimized_threshold
                ),
                default_threshold=0.5,
            )
        )

        output_paths = self.optimizer.save_results(
            validation_table=validation_table,
            selected_threshold=selected_threshold,
            test_comparison=test_comparison,
            dataset_name=dataset_name,
            feature_set=feature_set,
            model_name=model_name,
        )

        return {
            "dataset_key": dataset_key,
            "dataset_name": dataset_name,
            "feature_set": feature_set,
            "model_name": model_name,
            "optimized_threshold": (
                optimized_threshold
            ),
            "validation_table": (
                validation_table
            ),
            "selected_threshold": (
                selected_threshold
            ),
            "test_comparison": (
                test_comparison
            ),
            "output_paths": output_paths,
        }

    def run(
        self,
    ) -> dict[str, dict[str, Any]]:
        """
        Run every configured threshold-optimization experiment.
        """

        logger.info("=" * 70)
        logger.info("Threshold Optimization Runner Started")
        logger.info("=" * 70)

        results: dict[
            str,
            dict[str, Any],
        ] = {}

        for experiment in self.selected_experiments:
            dataset_key = str(
                experiment["dataset_key"]
            )

            feature_set = str(
                experiment["feature_set"]
            )

            model_name = str(
                experiment["model_name"]
            )

            result_key = "__".join(
                [
                    dataset_key,
                    feature_set,
                    ExperimentModelArchive._safe_name(
                        model_name
                    ),
                ]
            )

            results[result_key] = (
                self.run_experiment(
                    dataset_key=dataset_key,
                    feature_set=feature_set,
                    model_name=model_name,
                )
            )

        logger.info("=" * 70)
        logger.info(
            "Threshold Optimization Runner Finished: "
            "%d experiments completed.",
            len(results),
        )
        logger.info("=" * 70)

        return results