from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sklearn.model_selection import train_test_split

from src.analysis.feature_importance import (
    FeatureImportanceAnalyzer,
)
from src.experiments.model_archive import (
    ExperimentModelArchive,
)
from src.training.trainer import Trainer
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class FeatureImportanceRunner:
    """
    Run feature-importance analysis for selected archived models.

    The runner:

    1. Loads an archived experiment model.
    2. Loads the model metadata.
    3. Reads the original experiment dataset.
    4. Reconstructs the same held-out test split.
    5. Runs feature importance using held-out samples.

    Logistic Regression importance is based on fitted coefficients.

    Random Forest importance is based on permutation importance
    evaluated on the held-out test set.
    """

    TARGET_COLUMN = Trainer.TARGET_COLUMN

    def __init__(self) -> None:
        self.selected_experiments = list(
            Config.get(
                "feature_importance.experiments",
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

        self.output_directory = Path(
            Config.get(
                "feature_importance.output_directory",
                "data/reports/feature_importance",
            )
        )

        self.model_archive = (
            ExperimentModelArchive()
        )

        self.analyzer = FeatureImportanceAnalyzer(
            output_directory=str(
                self.output_directory
            )
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate selected feature-importance experiments.
        """

        if not self.selected_experiments:
            raise ValueError(
                "No feature-importance experiments are configured "
                "under 'feature_importance.experiments'."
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
                    "Feature-importance experiment "
                    f"{index} is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            dataset_key = str(
                experiment["dataset_key"]
            )

            if dataset_key not in self.dataset_settings:
                raise ValueError(
                    "Feature-importance experiment references an "
                    f"unknown dataset: '{dataset_key}'."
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

        path = self._resolve_path(
            configured_path
        )

        if not path.exists():
            raise FileNotFoundError(
                "Feature-importance training dataset was not "
                f"found: {path}"
            )

        return path

    def _load_feature_data(
        self,
        dataset_path: Path,
        metadata: dict[str, Any],
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Load the exact features expected by an archived model.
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
                "Archived model metadata contains no "
                "feature_columns."
            )

        missing_features = [
            column
            for column in feature_columns
            if column not in dataframe.columns
        ]

        if missing_features:
            raise ValueError(
                "The training dataset is missing archived model "
                f"features: {missing_features}"
            )

        X = dataframe[
            feature_columns
        ].copy()

        y = dataframe[
            self.TARGET_COLUMN
        ].copy()

        if X.isna().any().any():
            raise ValueError(
                "Feature-importance data contains missing values."
            )

        if y.nunique() != 2:
            raise ValueError(
                "Feature-importance analysis requires a binary "
                f"target. Found: {y.value_counts().to_dict()}"
            )

        return X, y

    def _held_out_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Reconstruct the same held-out split used by Trainer.
        """

        _, X_test, _, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        return (
            X_test,
            y_test,
        )

    def run_experiment(
        self,
        dataset_key: str,
        feature_set: str,
        model_name: str,
    ) -> pd.DataFrame:
        """
        Run one archived-model feature-importance analysis.
        """

        dataset_settings = (
            self.dataset_settings[
                dataset_key
            ]
        )

        dataset_name = str(
            dataset_settings.get(
                "display_name",
                dataset_key,
            )
        )

        logger.info("=" * 70)
        logger.info("Feature Importance Experiment")
        logger.info("Dataset     : %s", dataset_name)
        logger.info("Feature set : %s", feature_set)
        logger.info("Model       : %s", model_name)
        logger.info("=" * 70)

        model = self.model_archive.load_model(
            dataset_key=dataset_key,
            feature_set=feature_set,
            model_name=model_name,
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

        X_test, y_test = self._held_out_data(
            X,
            y,
        )

        logger.info(
            "Using %d held-out samples containing %d positives.",
            len(y_test),
            int((y_test == 1).sum()),
        )

        result = self.analyzer.analyze(
            model=model,
            X=X_test,
            y=y_test,
            dataset_name=dataset_name,
            feature_set=feature_set,
            model_name=model_name,
        )

        return result

    def run(
        self,
    ) -> dict[str, pd.DataFrame]:
        """
        Run every configured feature-importance experiment.
        """

        logger.info("=" * 70)
        logger.info("Feature Importance Runner Started")
        logger.info("=" * 70)

        results: dict[
            str,
            pd.DataFrame,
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
            "Feature Importance Runner Finished: "
            "%d experiments completed.",
            len(results),
        )
        logger.info("=" * 70)

        return results