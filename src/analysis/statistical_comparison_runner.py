from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.statistical_analyzer import (
    StatisticalAnalyzer,
)
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class StatisticalComparisonRunner:
    """
    Run paired statistical comparisons over per-experiment
    cross-validation fold files.

    The runner:

    - discovers all *_cv_folds.csv files;
    - derives dataset, feature-set and model identity from filenames;
    - consolidates fold-level results;
    - compares Logistic Regression versus Random Forest;
    - compares planned feature-set pairs;
    - saves consolidated statistical results.
    """

    REQUIRED_FOLD_COLUMNS = {
        "repeat",
        "fold",
        "fold_index",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    }

    COMPARISON_METRICS = [
        "f1",
        "roc_auc",
        "pr_auc",
    ]

    BASELINE_MODEL = (
        "Logistic Regression"
    )

    COMPARISON_MODEL = (
        "Random Forest"
    )

    FEATURE_SET_PAIRS = [
        (
            "static",
            "temporal",
        ),
        (
            "static",
            "lexical",
        ),
        (
            "static",
            "combined",
        ),
        (
            "temporal",
            "combined",
        ),
        (
            "lexical",
            "combined",
        ),
    ]

    VALID_FEATURE_SETS = {
        "static",
        "temporal",
        "lexical",
        "combined",
    }

    MODEL_SUFFIXES = {
        "_logistic_regression": (
            "Logistic Regression"
        ),
        "_random_forest": (
            "Random Forest"
        ),
    }

    DATASET_DISPLAY_NAMES = {
        "abcd": "ABCD",
        "multiwoz24": "MultiWOZ 2.4",
        "multiwoz_2_4": "MultiWOZ 2.4",
        "taskmaster": (
            "Taskmaster TM1-TM4"
        ),
        "taskmaster_tm1_tm4": (
            "Taskmaster TM1-TM4"
        ),
    }

    def __init__(
        self,
        input_directory: str | Path | None = None,
        output_directory: str | Path | None = None,
        confidence_level: float | None = None,
        bootstrap_iterations: int | None = None,
        random_state: int | None = None,
        significance_level: float | None = None,
    ) -> None:
        configured_input = (
            input_directory
            if input_directory is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "input_directory"
                ),
                "data/reports/cross_validation",
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "output_directory"
                ),
                (
                    "data/reports/"
                    "statistical_comparison"
                ),
            )
        )

        configured_confidence_level = (
            confidence_level
            if confidence_level is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "confidence_level"
                ),
                0.95,
            )
        )

        configured_bootstrap_iterations = (
            bootstrap_iterations
            if bootstrap_iterations is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "bootstrap_iterations"
                ),
                10000,
            )
        )

        configured_random_state = (
            random_state
            if random_state is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "random_state"
                ),
                42,
            )
        )

        configured_significance_level = (
            significance_level
            if significance_level is not None
            else Config.get(
                (
                    "statistical_comparison."
                    "significance_level"
                ),
                0.05,
            )
        )

        self.input_directory = Path(
            configured_input
        )

        self.output_directory = Path(
            configured_output
        )

        self.analyzer = StatisticalAnalyzer(
            confidence_level=float(
                configured_confidence_level
            ),
            bootstrap_iterations=int(
                configured_bootstrap_iterations
            ),
            random_state=int(
                configured_random_state
            ),
            significance_level=float(
                configured_significance_level
            ),
        )

    def discover_fold_files(
        self,
    ) -> list[Path]:
        """
        Discover all cross-validation fold result files.
        """

        if not self.input_directory.exists():
            raise FileNotFoundError(
                "Cross-validation results directory "
                f"was not found: {self.input_directory}"
            )

        files = sorted(
            self.input_directory.glob(
                "*_cv_folds.csv"
            )
        )

        if not files:
            raise FileNotFoundError(
                "No cross-validation fold files were found in: "
                f"{self.input_directory}"
            )

        return files

    @classmethod
    def parse_experiment_identity(
        cls,
        path: Path,
    ) -> tuple[
        str,
        str,
        str,
        str,
    ]:
        """
        Parse dataset, display name, feature set and model from a
        cross-validation fold filename.
        """

        suffix = "_cv_folds.csv"

        if not path.name.endswith(
            suffix
        ):
            raise ValueError(
                "Unable to parse cross-validation fold filename: "
                f"{path.name}"
            )

        base_name = path.name[
            :-len(suffix)
        ]

        model_name: str | None = None
        remaining = base_name

        for model_suffix, display_name in (
            cls.MODEL_SUFFIXES.items()
        ):
            if remaining.endswith(
                model_suffix
            ):
                model_name = display_name
                remaining = remaining[
                    :-len(model_suffix)
                ]
                break

        if model_name is None:
            raise ValueError(
                "Unable to parse cross-validation fold filename: "
                f"{path.name}"
            )

        feature_set: str | None = None
        dataset_key: str | None = None

        for candidate in (
            cls.VALID_FEATURE_SETS
        ):
            feature_suffix = (
                f"_{candidate}"
            )

            if remaining.endswith(
                feature_suffix
            ):
                feature_set = candidate
                dataset_key = remaining[
                    :-len(feature_suffix)
                ]
                break

        if not feature_set or not dataset_key:
            raise ValueError(
                "Unable to parse cross-validation fold filename: "
                f"{path.name}"
            )

        dataset_name = (
            cls.DATASET_DISPLAY_NAMES.get(
                dataset_key,
                dataset_key
                .replace(
                    "_",
                    " ",
                )
                .title(),
            )
        )

        return (
            dataset_key,
            dataset_name,
            feature_set,
            model_name,
        )

    @staticmethod
    def _load_fold_file(
        path: Path,
    ) -> pd.DataFrame:
        """
        Load and validate one cross-validation fold file.
        """

        try:
            results = pd.read_csv(
                path
            )
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                "Cross-validation fold file is empty: "
                f"{path}"
            ) from exc

        if results.empty:
            raise ValueError(
                "Cross-validation fold file is empty: "
                f"{path}"
            )

        missing_columns = (
            StatisticalComparisonRunner
            .REQUIRED_FOLD_COLUMNS
            - set(results.columns)
        )

        if missing_columns:
            raise ValueError(
                "Cross-validation fold file is missing columns "
                f"{sorted(missing_columns)}: {path}"
            )

        numeric_columns = [
            "repeat",
            "fold",
            "fold_index",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]

        validated = results.copy()

        for column in numeric_columns:
            validated[column] = pd.to_numeric(
                validated[column],
                errors="raise",
            )

        metric_columns = [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
        ]

        if validated[
            metric_columns
        ].isna().any().any():
            raise ValueError(
                "Statistical-comparison metrics "
                "contain missing values."
            )

        tolerance = 1e-12

        invalid_metric_values = validated[
            (
                validated[
                    metric_columns
                ]
                < -tolerance
            ).any(
                axis=1
            )
            | (
                validated[
                    metric_columns
                ]
                > (
                    1.0
                    + tolerance
                )
            ).any(
                axis=1
            )
        ]

        if not invalid_metric_values.empty:
            raise ValueError(
                "Statistical-comparison metric values "
                "must be between 0 and 1."
            )

        validated[
            metric_columns
        ] = validated[
            metric_columns
        ].clip(
            lower=0.0,
            upper=1.0,
        )

        identifier_columns = [
            "repeat",
            "fold",
            "fold_index",
        ]

        if (
            validated[
                identifier_columns
            ]
            < 1
        ).any().any():
            raise ValueError(
                "Statistical-comparison repeat, fold and "
                "fold_index identifiers must be at least 1."
            )

        duplicate_fold_indices = validated[
            "fold_index"
        ].duplicated(
            keep=False
        )

        if duplicate_fold_indices.any():
            raise ValueError(
                "Duplicate statistical-comparison "
                "fold rows were found:\n"
                f"{validated.loc[duplicate_fold_indices].to_string(index=False)}"
            )

        duplicate_repeat_folds = (
            validated.duplicated(
                subset=[
                    "repeat",
                    "fold",
                ],
                keep=False,
            )
        )

        if duplicate_repeat_folds.any():
            raise ValueError(
                "Duplicate repeat-fold combinations were found:\n"
                f"{validated.loc[duplicate_repeat_folds].to_string(index=False)}"
            )

        return validated

    def load_results(
        self,
    ) -> pd.DataFrame:
        """
        Load and consolidate all cross-validation fold files.
        """

        frames: list[
            pd.DataFrame
        ] = []

        for fold_path in (
            self.discover_fold_files()
        ):
            (
                dataset_key,
                dataset_name,
                feature_set,
                model_name,
            ) = self.parse_experiment_identity(
                fold_path
            )

            fold_results = self._load_fold_file(
                fold_path
            )

            fold_results = (
                fold_results.copy()
            )

            fold_results[
                "dataset_key"
            ] = dataset_key

            fold_results[
                "dataset_name"
            ] = dataset_name

            fold_results[
                "feature_set"
            ] = feature_set

            fold_results[
                "model_name"
            ] = model_name

            fold_results[
                "source_file"
            ] = fold_path.name

            frames.append(
                fold_results
            )

        consolidated = pd.concat(
            frames,
            ignore_index=True,
        )

        duplicate_rows = (
            consolidated.duplicated(
                subset=[
                    "dataset_key",
                    "feature_set",
                    "model_name",
                    "fold_index",
                ],
                keep=False,
            )
        )

        if duplicate_rows.any():
            raise ValueError(
                "Duplicate statistical-comparison "
                "fold rows were found:\n"
                f"{consolidated.loc[duplicate_rows].to_string(index=False)}"
            )

        return (
            consolidated.sort_values(
                [
                    "dataset_name",
                    "feature_set",
                    "model_name",
                    "fold_index",
                ]
            )
            .reset_index(
                drop=True
            )
        )

    @staticmethod
    def pair_experiments(
        baseline: pd.DataFrame,
        comparison: pd.DataFrame,
        metric: str,
    ) -> pd.DataFrame:
        """
        Align two experiment result frames by fold_index.

        The matching fold_index must also represent the same repeat
        and fold in both experiments.
        """

        normalized_metric = str(
            metric
        ).strip().lower()

        if normalized_metric not in (
            StatisticalComparisonRunner
            .COMPARISON_METRICS
        ):
            raise ValueError(
                "Unsupported statistical-comparison "
                f"metric: '{metric}'."
            )

        if normalized_metric not in (
            baseline.columns
        ):
            raise ValueError(
                "Baseline experiment does not contain "
                f"metric '{normalized_metric}'."
            )

        if normalized_metric not in (
            comparison.columns
        ):
            raise ValueError(
                "Comparison experiment does not contain "
                f"metric '{normalized_metric}'."
            )

        baseline_identifiers = set(
            baseline[
                "fold_index"
            ].tolist()
        )

        comparison_identifiers = set(
            comparison[
                "fold_index"
            ].tolist()
        )

        if (
            baseline_identifiers
            != comparison_identifiers
        ):
            raise ValueError(
                "Paired experiments do not contain "
                "identical fold_index identifiers."
            )

        baseline_values = baseline[
            [
                "repeat",
                "fold",
                "fold_index",
                normalized_metric,
            ]
        ].rename(
            columns={
                normalized_metric: (
                    "baseline_value"
                ),
            }
        )

        comparison_values = comparison[
            [
                "repeat",
                "fold",
                "fold_index",
                normalized_metric,
            ]
        ].rename(
            columns={
                "repeat": (
                    "comparison_repeat"
                ),
                "fold": (
                    "comparison_fold"
                ),
                normalized_metric: (
                    "comparison_value"
                ),
            }
        )

        paired = baseline_values.merge(
            comparison_values,
            on="fold_index",
            how="inner",
            validate="one_to_one",
        )

        inconsistent_mapping = paired[
            (
                paired["repeat"]
                != paired[
                    "comparison_repeat"
                ]
            )
            | (
                paired["fold"]
                != paired[
                    "comparison_fold"
                ]
            )
        ]

        if not inconsistent_mapping.empty:
            raise ValueError(
                "Paired experiments contain inconsistent "
                "repeat-fold mappings for matching fold_index "
                "identifiers."
            )

        if len(
            paired
        ) != len(
            baseline
        ):
            raise ValueError(
                "Paired experiment alignment produced "
                "an unexpected observation count."
            )

        paired = paired.drop(
            columns=[
                "comparison_repeat",
                "comparison_fold",
            ]
        )

        return (
            paired.sort_values(
                "fold_index"
            )
            .reset_index(
                drop=True
            )
        )

    def _analyze_pair(
        self,
        baseline: pd.DataFrame,
        comparison: pd.DataFrame,
        metric: str,
        identity: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Analyze one correctly paired experiment comparison.
        """

        paired = self.pair_experiments(
            baseline=baseline,
            comparison=comparison,
            metric=metric,
        )

        statistics = self.analyzer.compare(
            baseline_values=paired[
                "baseline_value"
            ],
            comparison_values=paired[
                "comparison_value"
            ],
            metric=metric,
        )

        return {
            **identity,
            **statistics,
        }

    def compare_models(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compare Logistic Regression with Random Forest for each
        dataset and feature set.
        """

        rows: list[
            dict[str, Any]
        ] = []

        grouped = results.groupby(
            [
                "dataset_key",
                "dataset_name",
                "feature_set",
            ],
            sort=True,
        )

        for (
            dataset_key,
            dataset_name,
            feature_set,
        ), group in grouped:
            baseline = group[
                group["model_name"]
                == self.BASELINE_MODEL
            ].copy()

            comparison = group[
                group["model_name"]
                == self.COMPARISON_MODEL
            ].copy()

            if baseline.empty:
                raise ValueError(
                    "Model comparison is missing baseline "
                    f"model '{self.BASELINE_MODEL}' for "
                    f"dataset='{dataset_key}', "
                    f"feature_set='{feature_set}'."
                )

            if comparison.empty:
                raise ValueError(
                    "Model comparison is missing comparison "
                    f"model '{self.COMPARISON_MODEL}' for "
                    f"dataset='{dataset_key}', "
                    f"feature_set='{feature_set}'."
                )

            for metric in (
                self.COMPARISON_METRICS
            ):
                rows.append(
                    self._analyze_pair(
                        baseline=baseline,
                        comparison=comparison,
                        metric=metric,
                        identity={
                            "comparison_type": "model",
                            "dataset_key": dataset_key,
                            "dataset_name": dataset_name,
                            "feature_set": feature_set,
                            "model_name": pd.NA,
                            "baseline_name": (
                                self.BASELINE_MODEL
                            ),
                            "comparison_name": (
                                self.COMPARISON_MODEL
                            ),
                        },
                    )
                )

        return pd.DataFrame(
            rows
        )

    def compare_feature_sets(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run planned paired feature-set comparisons for each
        dataset and model.
        """

        rows: list[
            dict[str, Any]
        ] = []

        grouped = results.groupby(
            [
                "dataset_key",
                "dataset_name",
                "model_name",
            ],
            sort=True,
        )

        for (
            dataset_key,
            dataset_name,
            model_name,
        ), group in grouped:
            for (
                baseline_feature_set,
                comparison_feature_set,
            ) in self.FEATURE_SET_PAIRS:
                baseline = group[
                    group["feature_set"]
                    == baseline_feature_set
                ].copy()

                comparison = group[
                    group["feature_set"]
                    == comparison_feature_set
                ].copy()

                if baseline.empty:
                    raise ValueError(
                        "Feature-set comparison is missing "
                        f"baseline feature set "
                        f"'{baseline_feature_set}' for "
                        f"dataset='{dataset_key}', "
                        f"model='{model_name}'."
                    )

                if comparison.empty:
                    raise ValueError(
                        "Feature-set comparison is missing "
                        f"comparison feature set "
                        f"'{comparison_feature_set}' for "
                        f"dataset='{dataset_key}', "
                        f"model='{model_name}'."
                    )

                for metric in (
                    self.COMPARISON_METRICS
                ):
                    rows.append(
                        self._analyze_pair(
                            baseline=baseline,
                            comparison=comparison,
                            metric=metric,
                            identity={
                                "comparison_type": (
                                    "feature_set"
                                ),
                                "dataset_key": dataset_key,
                                "dataset_name": dataset_name,
                                "feature_set": pd.NA,
                                "model_name": model_name,
                                "baseline_name": (
                                    baseline_feature_set
                                ),
                                "comparison_name": (
                                    comparison_feature_set
                                ),
                            },
                        )
                    )

        return pd.DataFrame(
            rows
        )

    def run_comparisons(
        self,
        results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Run all planned model and feature-set comparisons.
        """

        model_comparisons = (
            self.compare_models(
                results
            )
        )

        feature_comparisons = (
            self.compare_feature_sets(
                results
            )
        )

        comparison_results = pd.concat(
            [
                model_comparisons,
                feature_comparisons,
            ],
            ignore_index=True,
        )

        if comparison_results.empty:
            raise ValueError(
                "No statistical comparisons were generated."
            )

        return (
            comparison_results.sort_values(
                [
                    "comparison_type",
                    "dataset_name",
                    "feature_set",
                    "model_name",
                    "baseline_name",
                    "comparison_name",
                    "metric",
                ],
                na_position="last",
            )
            .reset_index(
                drop=True
            )
        )

    def save_results(
        self,
        comparison_results: pd.DataFrame,
    ) -> dict[str, Path]:
        """
        Save consolidated statistical comparison results.
        """

        if comparison_results.empty:
            raise ValueError(
                "Cannot save empty statistical "
                "comparison results."
            )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = (
            self.output_directory
            / "statistical_comparisons.csv"
        )

        comparison_results.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Saved statistical comparisons to: %s",
            output_path,
        )

        return {
            "statistical_comparisons": (
                output_path
            ),
        }

    def run(
        self,
    ) -> tuple[
        pd.DataFrame,
        dict[str, Path],
    ]:
        """
        Load fold files, run comparisons and save outputs.
        """

        logger.info("=" * 70)
        logger.info(
            "Statistical Comparison Runner Started"
        )
        logger.info("=" * 70)

        results = self.load_results()

        logger.info(
            "Loaded %d fold-level rows from %d experiments.",
            len(
                results
            ),
            results[
                [
                    "dataset_key",
                    "feature_set",
                    "model_name",
                ]
            ]
            .drop_duplicates()
            .shape[0],
        )

        comparison_results = (
            self.run_comparisons(
                results
            )
        )

        outputs = self.save_results(
            comparison_results
        )

        logger.info(
            "Generated %d statistical comparisons.",
            len(
                comparison_results
            ),
        )

        logger.info("=" * 70)
        logger.info(
            "Statistical Comparison Runner Finished"
        )
        logger.info("=" * 70)

        return (
            comparison_results,
            outputs,
        )