from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from src.labeling.label_generator import LabelGenerator
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class LabelSensitivityRunner:
    """
    Evaluate robustness to alternative rule-based label definitions.

    The runner:

    - loads existing conversation feature files;
    - applies configured label scenarios in memory;
    - records class distributions;
    - evaluates one selected model and feature set with repeated
      stratified cross-validation;
    - saves only sensitivity reports.

    Existing feature and training datasets are never overwritten.
    """

    TARGET_COLUMN = "intervention_worthy"

    NON_FEATURE_COLUMNS = {
        "conversation_id",
        "dataset",
        "split",
        "source_file",
        TARGET_COLUMN,
    }

    STATIC_PREFIX = "final_emotion_"

    TEMPORAL_COLUMNS = {
        "turn_count",
        "customer_turn_count",
        "agent_turn_count",
        "drift_score",
        "max_drift",
        "drift_variance",
        "emotion_change_rate",
        "flow_variability",
        "mean_intensity",
        "max_intensity",
        "intensity_variance",
        "customer_mean_drift",
        "agent_mean_drift",
    }

    LEXICAL_COLUMNS = {
        "coping_count",
        "distress_count",
    }

    VALID_FEATURE_SETS = {
        "static",
        "temporal",
        "lexical",
        "combined",
    }

    def __init__(self) -> None:
        self.scenarios = dict(
            Config.get(
                "label_sensitivity.scenarios",
                {},
            )
        )

        self.dataset_settings = dict(
            Config.get(
                "label_sensitivity.datasets",
                {},
            )
        )

        self.feature_set = str(
            Config.get(
                "label_sensitivity.feature_set",
                "combined",
            )
        ).strip().lower()

        self.model_name = str(
            Config.get(
                "label_sensitivity.model_name",
                "Random Forest",
            )
        )

        self.n_splits = int(
            Config.get(
                "label_sensitivity.n_splits",
                5,
            )
        )

        self.n_repeats = int(
            Config.get(
                "label_sensitivity.n_repeats",
                3,
            )
        )

        self.random_state = int(
            Config.get(
                "label_sensitivity.random_state",
                42,
            )
        )

        self.minimum_positive_samples = int(
            Config.get(
                "label_sensitivity.minimum_positive_samples",
                5,
            )
        )

        self.output_directory = Path(
            Config.get(
                "label_sensitivity.output_directory",
                "data/reports/label_sensitivity",
            )
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """
        Validate label-sensitivity settings.
        """

        if not self.scenarios:
            raise ValueError(
                "No label-sensitivity scenarios are configured."
            )

        required_fields = {
            "display_name",
            "drift_threshold",
            "flow_variability_threshold",
            "coping_threshold",
            "distress_threshold",
        }

        for scenario_key, scenario in (
            self.scenarios.items()
        ):
            missing_fields = (
                required_fields
                - set(scenario)
            )

            if missing_fields:
                raise ValueError(
                    f"Scenario '{scenario_key}' is missing fields: "
                    f"{sorted(missing_fields)}"
                )

            numeric_thresholds = {
                "drift_threshold": (
                    scenario["drift_threshold"]
                ),
                "flow_variability_threshold": (
                    scenario[
                        "flow_variability_threshold"
                    ]
                ),
                "coping_threshold": (
                    scenario["coping_threshold"]
                ),
                "distress_threshold": (
                    scenario["distress_threshold"]
                ),
            }

            for name, value in numeric_thresholds.items():
                if float(value) < 0:
                    raise ValueError(
                        f"Scenario '{scenario_key}' threshold "
                        f"'{name}' cannot be negative."
                    )

        if not self.dataset_settings:
            raise ValueError(
                "No label-sensitivity datasets are configured."
            )

        if self.feature_set not in (
            self.VALID_FEATURE_SETS
        ):
            raise ValueError(
                "Unsupported label-sensitivity feature set: "
                f"'{self.feature_set}'."
            )

        if self.model_name != "Random Forest":
            raise ValueError(
                "Label sensitivity currently supports only "
                "'Random Forest'."
            )

        if self.n_splits < 2:
            raise ValueError(
                "label_sensitivity.n_splits must be at least 2."
            )

        if self.n_repeats < 1:
            raise ValueError(
                "label_sensitivity.n_repeats must be at least 1."
            )

        if self.minimum_positive_samples < 1:
            raise ValueError(
                "minimum_positive_samples must be at least 1."
            )

    @staticmethod
    def _resolve_path(
        configured_path: str | Path,
    ) -> Path:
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
        Resolve one conversation feature file.
        """

        if dataset_key not in self.dataset_settings:
            raise ValueError(
                f"Unknown label-sensitivity dataset: "
                f"'{dataset_key}'."
            )

        settings = self.dataset_settings[
            dataset_key
        ]

        configured_path = settings.get(
            "features_path"
        )

        if not configured_path:
            raise ValueError(
                f"Dataset '{dataset_key}' has no "
                "features_path."
            )

        path = self._resolve_path(
            configured_path
        )

        if not path.exists():
            raise FileNotFoundError(
                "Conversation feature file was not found: "
                f"{path}"
            )

        return path

    def load_features(
        self,
        dataset_key: str,
    ) -> pd.DataFrame:
        """
        Load existing conversation features without altering them.
        """

        path = self._dataset_path(
            dataset_key
        )

        features = pd.read_parquet(
            path
        )

        if features.empty:
            raise ValueError(
                "Conversation feature file is empty: "
                f"{path}"
            )

        required_columns = {
            "drift_score",
            "flow_variability",
            "coping_count",
            "distress_count",
        }

        missing_columns = (
            required_columns
            - set(features.columns)
        )

        if missing_columns:
            raise ValueError(
                "Conversation features are missing columns: "
                f"{sorted(missing_columns)}"
            )

        if self.TARGET_COLUMN in features.columns:
            features = features.drop(
                columns=[
                    self.TARGET_COLUMN
                ]
            )

        return features.copy()

    def generate_labels(
        self,
        feature_df: pd.DataFrame,
        scenario_key: str,
        scenario: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Apply one scenario through the existing LabelGenerator.
        """

        logger.info(
            "Generating sensitivity labels for scenario=%s",
            scenario_key,
        )

        generator = LabelGenerator(
            drift_threshold=float(
                scenario[
                    "drift_threshold"
                ]
            ),
            flow_variability_threshold=float(
                scenario[
                    "flow_variability_threshold"
                ]
            ),
            coping_threshold=int(
                scenario[
                    "coping_threshold"
                ]
            ),
            distress_threshold=int(
                scenario[
                    "distress_threshold"
                ]
            ),
        )

        return generator.generate(
            feature_df
        )

    @staticmethod
    def class_distribution(
        labeled_df: pd.DataFrame,
    ) -> dict[str, int | float]:
        """
        Return class counts for one scenario.
        """

        if (
            LabelSensitivityRunner.TARGET_COLUMN
            not in labeled_df.columns
        ):
            raise ValueError(
                "Labeled data does not contain "
                "'intervention_worthy'."
            )

        target = labeled_df[
            LabelSensitivityRunner.TARGET_COLUMN
        ]

        total_samples = int(
            len(target)
        )

        positive_samples = int(
            (target == 1).sum()
        )

        negative_samples = int(
            (target == 0).sum()
        )

        positive_rate = (
            float(
                positive_samples
                / total_samples
            )
            if total_samples > 0
            else 0.0
        )

        return {
            "total_samples": total_samples,
            "positive_samples": (
                positive_samples
            ),
            "negative_samples": (
                negative_samples
            ),
            "positive_rate": (
                positive_rate
            ),
        }

    def _select_feature_columns(
        self,
        labeled_df: pd.DataFrame,
    ) -> list[str]:
        """
        Select the configured sensitivity feature set.
        """

        numeric_columns = [
            column
            for column in labeled_df.columns
            if pd.api.types.is_numeric_dtype(
                labeled_df[column]
            )
            and column not in self.NON_FEATURE_COLUMNS
        ]

        if self.feature_set == "static":
            selected = [
                column
                for column in numeric_columns
                if column.startswith(
                    self.STATIC_PREFIX
                )
            ]

        elif self.feature_set == "temporal":
            selected = [
                column
                for column in numeric_columns
                if column in self.TEMPORAL_COLUMNS
            ]

        elif self.feature_set == "lexical":
            selected = [
                column
                for column in numeric_columns
                if column in self.LEXICAL_COLUMNS
            ]

        else:
            selected = numeric_columns

        if not selected:
            raise ValueError(
                "No feature columns were selected for "
                f"feature set '{self.feature_set}'."
            )

        return selected

    def prepare_features(
        self,
        labeled_df: pd.DataFrame,
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Build X and y for one sensitivity scenario.
        """

        if self.TARGET_COLUMN not in (
            labeled_df.columns
        ):
            raise ValueError(
                "Sensitivity dataset does not contain "
                "'intervention_worthy'."
            )

        feature_columns = (
            self._select_feature_columns(
                labeled_df
            )
        )

        X = labeled_df[
            feature_columns
        ].copy()

        y = labeled_df[
            self.TARGET_COLUMN
        ].astype(int).copy()

        if X.isna().any().any():
            missing_counts = (
                X.isna()
                .sum()
            )

            affected = missing_counts[
                missing_counts > 0
            ].to_dict()

            raise ValueError(
                "Sensitivity features contain missing values: "
                f"{affected}"
            )

        return X, y

    def build_model(
        self,
    ) -> RandomForestClassifier:
        """
        Build the selected sensitivity classifier.
        """

        return RandomForestClassifier(
            n_estimators=int(
                Config.get(
                    "random_forest.n_estimators",
                    200,
                )
            ),
            max_depth=Config.get(
                "random_forest.max_depth",
                15,
            ),
            class_weight=Config.get(
                "random_forest.class_weight",
                "balanced",
            ),
            random_state=self.random_state,
            n_jobs=-1,
        )

    def validate_scenario_eligibility(
        self,
        y: pd.Series,
    ) -> None:
        """
        Confirm that repeated stratified CV is valid.
        """

        class_counts = y.value_counts()

        if set(
            class_counts.index.tolist()
        ) != {
            0,
            1,
        }:
            raise ValueError(
                "Sensitivity analysis requires both target "
                f"classes. Found: {class_counts.to_dict()}"
            )

        positive_samples = int(
            class_counts.get(
                1,
                0,
            )
        )

        if (
            positive_samples
            < self.minimum_positive_samples
        ):
            raise ValueError(
                "Scenario contains only "
                f"{positive_samples} positive samples; "
                "minimum required is "
                f"{self.minimum_positive_samples}."
            )

        minority_count = int(
            class_counts.min()
        )

        if minority_count < self.n_splits:
            raise ValueError(
                "Scenario contains only "
                f"{minority_count} minority-class samples, "
                f"but n_splits is {self.n_splits}."
            )

    @staticmethod
    def _fold_metrics(
        y_true: pd.Series,
        y_prediction: pd.Series,
        y_probability: pd.Series,
    ) -> dict[str, float | int]:
        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_prediction,
            labels=[
                0,
                1,
            ],
        ).ravel()

        return {
            "test_samples": int(
                len(y_true)
            ),
            "actual_positive": int(
                (y_true == 1).sum()
            ),
            "predicted_positive": int(
                y_prediction.sum()
            ),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "accuracy": float(
                accuracy_score(
                    y_true,
                    y_prediction,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_true,
                    y_prediction,
                )
            ),
            "precision": float(
                precision_score(
                    y_true,
                    y_prediction,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    y_prediction,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    y_prediction,
                    zero_division=0,
                )
            ),
            "roc_auc": float(
                roc_auc_score(
                    y_true,
                    y_probability,
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    y_true,
                    y_probability,
                )
            ),
        }

    @staticmethod
    def _summarize_folds(
        fold_results: pd.DataFrame,
    ) -> pd.DataFrame:
        metric_columns = [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]

        rows: list[
            dict[str, Any]
        ] = []

        identity = {
            "dataset_key": (
                fold_results.iloc[0][
                    "dataset_key"
                ]
            ),
            "dataset_name": (
                fold_results.iloc[0][
                    "dataset_name"
                ]
            ),
            "scenario_key": (
                fold_results.iloc[0][
                    "scenario_key"
                ]
            ),
            "scenario_name": (
                fold_results.iloc[0][
                    "scenario_name"
                ]
            ),
            "feature_set": (
                fold_results.iloc[0][
                    "feature_set"
                ]
            ),
            "model_name": (
                fold_results.iloc[0][
                    "model_name"
                ]
            ),
            "n_folds": int(
                len(fold_results)
            ),
        }

        for metric in metric_columns:
            values = fold_results[
                metric
            ].astype(float)

            rows.append(
                {
                    **identity,
                    "metric": metric,
                    "mean": float(
                        values.mean()
                    ),
                    "std": float(
                        values.std(
                            ddof=1
                        )
                    ),
                    "min": float(
                        values.min()
                    ),
                    "max": float(
                        values.max()
                    ),
                }
            )

        return pd.DataFrame(
            rows
        )

    def run_cross_validation(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_key: str,
        dataset_name: str,
        scenario_key: str,
        scenario_name: str,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
    ]:
        """
        Run repeated stratified cross-validation.
        """

        self.validate_scenario_eligibility(
            y
        )

        splitter = RepeatedStratifiedKFold(
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
        )

        fold_rows: list[
            dict[str, Any]
        ] = []

        for fold_number, (
            train_indices,
            test_indices,
        ) in enumerate(
            splitter.split(
                X,
                y,
            ),
            start=1,
        ):
            model = clone(
                self.build_model()
            )

            X_train = X.iloc[
                train_indices
            ]

            X_test = X.iloc[
                test_indices
            ]

            y_train = y.iloc[
                train_indices
            ]

            y_test = y.iloc[
                test_indices
            ]

            model.fit(
                X_train,
                y_train,
            )

            prediction = pd.Series(
                model.predict(
                    X_test
                ),
                index=y_test.index,
                dtype=int,
            )

            classes = list(
                model.classes_
            )

            positive_index = (
                classes.index(
                    1
                )
            )

            probability = pd.Series(
                model.predict_proba(
                    X_test
                )[
                    :,
                    positive_index,
                ],
                index=y_test.index,
                dtype=float,
            )

            metrics = self._fold_metrics(
                y_true=y_test,
                y_prediction=prediction,
                y_probability=probability,
            )

            fold_rows.append(
                {
                    "dataset_key": (
                        dataset_key
                    ),
                    "dataset_name": (
                        dataset_name
                    ),
                    "scenario_key": (
                        scenario_key
                    ),
                    "scenario_name": (
                        scenario_name
                    ),
                    "feature_set": (
                        self.feature_set
                    ),
                    "model_name": (
                        self.model_name
                    ),
                    "fold": fold_number,
                    **metrics,
                }
            )

        fold_results = pd.DataFrame(
            fold_rows
        )

        summary = self._summarize_folds(
            fold_results
        )

        return (
            fold_results,
            summary,
        )

    def run_dataset(
        self,
        dataset_key: str,
    ) -> dict[str, Any]:
        """
        Run every label scenario for one dataset.

        Ineligible scenarios retain their label-distribution record
        but are skipped for cross-validation.
        """

        settings = self.dataset_settings[
            dataset_key
        ]

        dataset_name = str(
            settings.get(
                "display_name",
                dataset_key,
            )
        )

        features = self.load_features(
            dataset_key
        )

        distributions: list[
            dict[str, Any]
        ] = []

        fold_frames: list[
            pd.DataFrame
        ] = []

        summary_frames: list[
            pd.DataFrame
        ] = []

        for scenario_key, scenario in (
            self.scenarios.items()
        ):
            scenario_name = str(
                scenario.get(
                    "display_name",
                    scenario_key,
                )
            )

            labeled = self.generate_labels(
                feature_df=features,
                scenario_key=scenario_key,
                scenario=scenario,
            )

            distribution = self.class_distribution(
                labeled
            )

            distribution_row: dict[str, Any] = {
                "dataset_key": dataset_key,
                "dataset_name": dataset_name,
                "scenario_key": scenario_key,
                "scenario_name": scenario_name,
                "drift_threshold": float(
                    scenario[
                        "drift_threshold"
                    ]
                ),
                "flow_variability_threshold": float(
                    scenario[
                        "flow_variability_threshold"
                    ]
                ),
                "coping_threshold": int(
                    scenario[
                        "coping_threshold"
                    ]
                ),
                "distress_threshold": int(
                    scenario[
                        "distress_threshold"
                    ]
                ),
                **distribution,
            }

            X, y = self.prepare_features(
                labeled
            )

            try:
                self.validate_scenario_eligibility(
                    y
                )

            except ValueError as exc:
                logger.warning(
                    "Skipping cross-validation for "
                    "dataset=%s, scenario=%s: %s",
                    dataset_key,
                    scenario_key,
                    exc,
                )

                distribution_row[
                    "cv_status"
                ] = "skipped"

                distribution_row[
                    "cv_skip_reason"
                ] = str(exc)

                # Always retain the distribution row, even when
                # cross-validation cannot be run.
                distributions.append(
                    distribution_row
                )

                continue

            distribution_row[
                "cv_status"
            ] = "completed"

            distribution_row[
                "cv_skip_reason"
            ] = ""

            # Always retain completed scenario distribution rows.
            distributions.append(
                distribution_row
            )

            fold_results, summary_results = (
                self.run_cross_validation(
                    X=X,
                    y=y,
                    dataset_key=dataset_key,
                    dataset_name=dataset_name,
                    scenario_key=scenario_key,
                    scenario_name=scenario_name,
                )
            )

            fold_frames.append(
                fold_results
            )

            summary_frames.append(
                summary_results
            )

        return {
            "distributions": pd.DataFrame(
                distributions
            ),
            "fold_results": (
                pd.concat(
                    fold_frames,
                    ignore_index=True,
                )
                if fold_frames
                else pd.DataFrame()
            ),
            "summary_results": (
                pd.concat(
                    summary_frames,
                    ignore_index=True,
                )
                if summary_frames
                else pd.DataFrame()
            ),
        }

    def save_results(
        self,
        distributions: pd.DataFrame,
        fold_results: pd.DataFrame,
        summary_results: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Save the three core sensitivity result files.
        """

        if distributions.empty:
            raise ValueError(
                "Cannot save empty label distributions."
            )

        if fold_results.empty:
            raise ValueError(
                "Cannot save empty fold results."
            )

        if summary_results.empty:
            raise ValueError(
                "Cannot save empty summary results."
            )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        distribution_path = (
            self.output_directory
            / "label_distribution.csv"
        )

        fold_path = (
            self.output_directory
            / "label_sensitivity_fold_results.csv"
        )

        summary_path = (
            self.output_directory
            / "label_sensitivity_summary.csv"
        )

        distributions.to_csv(
            distribution_path,
            index=False,
        )

        fold_results.to_csv(
            fold_path,
            index=False,
        )

        summary_results.to_csv(
            summary_path,
            index=False,
        )

        logger.info(
            "Saved label-sensitivity results to: %s",
            self.output_directory,
        )

        return {
            "label_distribution": (
                distribution_path
            ),
            "fold_results": fold_path,
            "summary_results": (
                summary_path
            ),
        }

    def run(
        self,
    ) -> tuple[
        dict[str, pd.DataFrame],
        dict[str, Path],
    ]:
        """
        Run sensitivity analysis across enabled datasets.
        """

        logger.info("=" * 70)
        logger.info("Label Sensitivity Runner Started")
        logger.info("=" * 70)

        distribution_frames: list[
            pd.DataFrame
        ] = []

        fold_frames: list[
            pd.DataFrame
        ] = []

        summary_frames: list[
            pd.DataFrame
        ] = []

        enabled_datasets = [
            dataset_key
            for dataset_key, settings
            in self.dataset_settings.items()
            if bool(
                settings.get(
                    "enabled",
                    True,
                )
            )
        ]

        if not enabled_datasets:
            raise ValueError(
                "No enabled label-sensitivity datasets."
            )

        for dataset_number, dataset_key in enumerate(
            enabled_datasets,
            start=1,
        ):
            logger.info(
                "Label-sensitivity dataset %d/%d: %s",
                dataset_number,
                len(enabled_datasets),
                dataset_key,
            )

            result = self.run_dataset(
                dataset_key
            )

            distribution_frames.append(
                result["distributions"]
            )

            fold_frames.append(
                result["fold_results"]
            )

            summary_frames.append(
                result["summary_results"]
            )

        distributions = pd.concat(
            distribution_frames,
            ignore_index=True,
        )

        fold_results = pd.concat(
            fold_frames,
            ignore_index=True,
        )

        summary_results = pd.concat(
            summary_frames,
            ignore_index=True,
        )

        distributions = distributions.sort_values(
            [
                "dataset_name",
                "scenario_key",
            ]
        ).reset_index(
            drop=True
        )

        fold_results = fold_results.sort_values(
            [
                "dataset_name",
                "scenario_key",
                "fold",
            ]
        ).reset_index(
            drop=True
        )

        summary_results = (
            summary_results.sort_values(
                [
                    "dataset_name",
                    "scenario_key",
                    "metric",
                ]
            )
            .reset_index(drop=True)
        )

        outputs = self.save_results(
            distributions=distributions,
            fold_results=fold_results,
            summary_results=summary_results,
        )

        logger.info("=" * 70)
        logger.info(
            "Label Sensitivity Runner Finished: "
            "%d datasets, %d scenarios.",
            len(enabled_datasets),
            len(self.scenarios),
        )
        logger.info("=" * 70)

        return (
            {
                "distributions": distributions,
                "fold_results": fold_results,
                "summary_results": (
                    summary_results
                ),
            },
            outputs,
        )