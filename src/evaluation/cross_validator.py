from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from sklearn.base import clone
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

from src.utils.config import Config
from src.utils.logger import Logger
from src.utils.pipeline_control import PipelineControl


logger = Logger.get_logger(__name__)


class CrossValidator:
    """
    Evaluate a binary classifier using repeated stratified
    cross-validation.

    Fold-level results and metric summaries are saved separately.
    """

    TARGET_CLASS = 1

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

    def __init__(
        self,
        n_splits: int | None = None,
        n_repeats: int | None = None,
        random_state: int | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        self.n_splits = int(
            n_splits
            if n_splits is not None
            else Config.get(
                "cross_validation.n_splits",
                5,
            )
        )

        self.n_repeats = int(
            n_repeats
            if n_repeats is not None
            else Config.get(
                "cross_validation.n_repeats",
                5,
            )
        )

        self.random_state = int(
            random_state
            if random_state is not None
            else Config.get(
                "cross_validation.random_state",
                42,
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                "cross_validation.output_directory",
                "data/reports/cross_validation",
            )
        )

        self.output_directory = Path(
            configured_output
        )

        self._validate_settings()

    def _validate_settings(self) -> None:
        if self.n_splits < 2:
            raise ValueError(
                "cross_validation.n_splits must be at least 2."
            )

        if self.n_repeats < 1:
            raise ValueError(
                "cross_validation.n_repeats must be at least 1."
            )

    @staticmethod
    def _safe_name(value: str) -> str:
        """
        Convert a display name into a filename-safe identifier.
        """

        normalized = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            value.strip().lower(),
        )

        return normalized.strip("_")

    def _validate_target(
        self,
        y: pd.Series,
    ) -> None:
        """
        Confirm that repeated stratified splitting is possible.
        """

        class_counts = y.value_counts()

        if len(class_counts) != 2:
            raise ValueError(
                "Cross-validation requires exactly two target "
                f"classes. Found: {class_counts.to_dict()}"
            )

        minority_count = int(
            class_counts.min()
        )

        if minority_count < self.n_splits:
            raise ValueError(
                "The minority class contains only "
                f"{minority_count} samples, but n_splits is "
                f"{self.n_splits}. Reduce n_splits to "
                f"{minority_count} or fewer."
            )

    @staticmethod
    def _prediction_scores(
        model: Any,
        X_test: pd.DataFrame,
    ) -> pd.Series:
        """
        Return continuous positive-class prediction scores.

        Probability estimates are preferred. A decision function
        is used when predict_proba is unavailable.
        """

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                X_test
            )

            classes = list(model.classes_)

            if CrossValidator.TARGET_CLASS not in classes:
                raise ValueError(
                    "The fitted classifier does not contain the "
                    "positive class."
                )

            positive_index = classes.index(
                CrossValidator.TARGET_CLASS
            )

            return pd.Series(
                probabilities[:, positive_index],
                index=X_test.index,
                dtype=float,
            )

        if hasattr(model, "decision_function"):
            scores = model.decision_function(
                X_test
            )

            return pd.Series(
                scores,
                index=X_test.index,
                dtype=float,
            )

        raise TypeError(
            "The classifier must implement predict_proba() "
            "or decision_function() for ROC-AUC and PR-AUC."
        )

    @staticmethod
    def _calculate_metrics(
        y_true: pd.Series,
        y_pred: pd.Series,
        y_score: pd.Series,
    ) -> dict[str, float | int]:
        """
        Calculate binary-classification metrics for one fold.
        """

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        specificity = (
            float(tn / (tn + fp))
            if (tn + fp) > 0
            else 0.0
        )

        return {
            "test_samples": int(len(y_true)),
            "actual_negative": int(
                (y_true == 0).sum()
            ),
            "actual_positive": int(
                (y_true == 1).sum()
            ),
            "predicted_negative": int(
                (y_pred == 0).sum()
            ),
            "predicted_positive": int(
                (y_pred == 1).sum()
            ),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "accuracy": float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),
            "precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0,
                )
            ),
            "specificity": specificity,
            "roc_auc": float(
                roc_auc_score(
                    y_true,
                    y_score,
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    y_true,
                    y_score,
                )
            ),
        }

    def evaluate(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_name: str,
        feature_set: str,
        model_name: str,
        save_results: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run repeated stratified cross-validation.

        Returns:
            fold_results:
                One row per validation fold.

            summary:
                Mean, standard deviation, minimum, maximum and
                approximate 95% interval for every metric.
        """

        if len(X) != len(y):
            raise ValueError(
                "X and y must contain the same number of rows."
            )

        if X.empty:
            raise ValueError(
                "Cross-validation feature data is empty."
            )

        if X.isna().any().any():
            raise ValueError(
                "Cross-validation features contain missing values."
            )

        self._validate_target(y)

        splitter = RepeatedStratifiedKFold(
            n_splits=self.n_splits,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
        )

        total_folds = (
            self.n_splits
            * self.n_repeats
        )

        logger.info("=" * 70)
        logger.info("Repeated Stratified Cross-Validation")
        logger.info("Dataset     : %s", dataset_name)
        logger.info("Feature set : %s", feature_set)
        logger.info("Model       : %s", model_name)
        logger.info(
            "Folds       : %d × %d = %d",
            self.n_splits,
            self.n_repeats,
            total_folds,
        )
        logger.info("=" * 70)

        rows: list[dict[str, Any]] = []

        for fold_index, (
            train_indices,
            test_indices,
        ) in enumerate(
            splitter.split(X, y),
            start=1,
        ):
            PipelineControl.check_stop(
                f"before cross-validation fold {fold_index}"
            )

            repeat_number = (
                (fold_index - 1)
                // self.n_splits
                + 1
            )

            fold_number = (
                (fold_index - 1)
                % self.n_splits
                + 1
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

            fold_model = clone(model)

            fold_model.fit(
                X_train,
                y_train,
            )

            predictions = pd.Series(
                fold_model.predict(X_test),
                index=y_test.index,
            )

            scores = self._prediction_scores(
                fold_model,
                X_test,
            )

            metrics = self._calculate_metrics(
                y_true=y_test,
                y_pred=predictions,
                y_score=scores,
            )

            row = {
                "dataset_name": dataset_name,
                "feature_set": feature_set,
                "model_name": model_name,
                "repeat": repeat_number,
                "fold": fold_number,
                "fold_index": fold_index,
                "train_samples": int(
                    len(train_indices)
                ),
                "train_positive": int(
                    (y_train == 1).sum()
                ),
                **metrics,
            }

            rows.append(row)

            logger.info(
                "Fold %d/%d | repeat=%d fold=%d | "
                "PR-AUC=%.6f F1=%.6f Recall=%.6f",
                fold_index,
                total_folds,
                repeat_number,
                fold_number,
                metrics["pr_auc"],
                metrics["f1"],
                metrics["recall"],
            )

        fold_results = pd.DataFrame(
            rows
        )

        summary = self.summarize(
            fold_results=fold_results,
            dataset_name=dataset_name,
            feature_set=feature_set,
            model_name=model_name,
        )

        if save_results:
            self.save_results(
                fold_results=fold_results,
                summary=summary,
                dataset_name=dataset_name,
                feature_set=feature_set,
                model_name=model_name,
            )

        return fold_results, summary

    def summarize(
        self,
        fold_results: pd.DataFrame,
        dataset_name: str,
        feature_set: str,
        model_name: str,
    ) -> pd.DataFrame:
        """
        Produce one summary row per evaluation metric.

        The confidence interval is a descriptive normal
        approximation across fold scores. Repeated folds are not
        completely independent, so it should not be described as
        a formal population-level confidence interval.
        """

        rows = []

        sample_count = len(
            fold_results
        )

        for metric in self.METRIC_COLUMNS:
            values = pd.to_numeric(
                fold_results[metric],
                errors="raise",
            )

            mean_value = float(
                values.mean()
            )

            standard_deviation = float(
                values.std(ddof=1)
            )

            standard_error = (
                standard_deviation
                / math.sqrt(sample_count)
            )

            margin = (
                1.96
                * standard_error
            )

            rows.append(
                {
                    "dataset_name": dataset_name,
                    "feature_set": feature_set,
                    "model_name": model_name,
                    "metric": metric,
                    "n_folds": sample_count,
                    "mean": mean_value,
                    "std": standard_deviation,
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "ci_95_lower": max(
                        0.0,
                        mean_value - margin,
                    ),
                    "ci_95_upper": min(
                        1.0,
                        mean_value + margin,
                    ),
                }
            )

        return pd.DataFrame(rows)

    def save_results(
        self,
        fold_results: pd.DataFrame,
        summary: pd.DataFrame,
        dataset_name: str,
        feature_set: str,
        model_name: str,
    ) -> tuple[Path, Path]:
        """
        Save fold-level and summary cross-validation results.
        """

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        base_name = "_".join(
            [
                self._safe_name(dataset_name),
                self._safe_name(feature_set),
                self._safe_name(model_name),
            ]
        )

        folds_path = (
            self.output_directory
            / f"{base_name}_cv_folds.csv"
        )

        summary_path = (
            self.output_directory
            / f"{base_name}_cv_summary.csv"
        )

        fold_results.to_csv(
            folds_path,
            index=False,
        )

        summary.to_csv(
            summary_path,
            index=False,
        )

        logger.info(
            "Saved fold results to: %s",
            folds_path,
        )

        logger.info(
            "Saved CV summary to: %s",
            summary_path,
        )

        return folds_path, summary_path