import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ModelEvaluator:
    """
    Evaluate binary classifiers with metrics suitable for severe
    class imbalance.

    Expected target labels:

        0 = not intervention-worthy
        1 = intervention-worthy
    """

    def __init__(
        self,
        dataset_name: str = "unknown",
    ):
        self.dataset_name = dataset_name

        self.output_directory = Path(
            Config.get(
                "evaluation.output_directory",
                "data/reports/model_evaluation",
            )
        )

    def evaluate(
        self,
        model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str,
    ) -> dict[str, Any]:
        """
        Evaluate a fitted classifier and save the result as JSON.

        Args:
            model:
                Fitted scikit-learn compatible classifier.

            X_test:
                Test feature matrix.

            y_test:
                Ground-truth binary target.

            model_name:
                Human-readable model name.

        Returns:
            Serializable dictionary containing metrics and metadata.
        """

        if len(X_test) == 0:
            raise ValueError(
                "Cannot evaluate using an empty test dataset."
            )

        if len(y_test) != len(X_test):
            raise ValueError(
                "X_test and y_test contain different numbers of rows."
            )

        y_true = np.asarray(
            y_test,
            dtype=int,
        )

        y_pred = np.asarray(
            model.predict(X_test),
            dtype=int,
        )

        y_score = self._get_positive_scores(
            model=model,
            X_test=X_test,
        )

        metrics = self._calculate_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_score=y_score,
        )

        report = {
            "dataset_name": self.dataset_name,
            "model_name": model_name,
            "generated_at": datetime.now().isoformat(),
            "test_samples": int(len(y_true)),
            "actual_distribution": self._value_counts(
                y_true
            ),
            "predicted_distribution": self._value_counts(
                y_pred
            ),
            "metrics": metrics,
            "classification_report": (
                classification_report(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                    target_names=[
                        "not_intervention_worthy",
                        "intervention_worthy",
                    ],
                    output_dict=True,
                    zero_division=0,
                )
            ),
        }

        self._log_report(report)
        self._save_report(report)

        return report

    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_score: np.ndarray | None,
    ) -> dict[str, Any]:
        """Calculate classification metrics."""

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )

        tn, fp, fn, tp = (
            int(value)
            for value in matrix.ravel()
        )

        specificity = self._safe_divide(
            tn,
            tn + fp,
        )

        negative_predictive_value = self._safe_divide(
            tn,
            tn + fn,
        )

        false_positive_rate = self._safe_divide(
            fp,
            fp + tn,
        )

        false_negative_rate = self._safe_divide(
            fn,
            fn + tp,
        )

        metrics: dict[str, Any] = {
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
                    pos_label=1,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    pos_label=1,
                    zero_division=0,
                )
            ),
            "specificity": specificity,
            "negative_predictive_value": (
                negative_predictive_value
            ),
            "false_positive_rate": (
                false_positive_rate
            ),
            "false_negative_rate": (
                false_negative_rate
            ),
            "confusion_matrix": {
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            },
        }

        metrics.update(
            self._calculate_probability_metrics(
                y_true=y_true,
                y_score=y_score,
            )
        )

        return metrics

    @staticmethod
    def _calculate_probability_metrics(
        y_true: np.ndarray,
        y_score: np.ndarray | None,
    ) -> dict[str, float | None]:
        """
        Calculate ROC-AUC and PR-AUC when valid probability scores
        and both target classes are available.
        """

        probability_metrics: dict[
            str,
            float | None
        ] = {
            "roc_auc": None,
            "pr_auc": None,
        }

        if y_score is None:
            logger.warning(
                "The model does not expose probability or "
                "decision scores. ROC-AUC and PR-AUC "
                "will not be calculated."
            )
            return probability_metrics

        if len(np.unique(y_true)) < 2:
            logger.warning(
                "The test target contains only one class. "
                "ROC-AUC and PR-AUC are undefined."
            )
            return probability_metrics

        probability_metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                y_score,
            )
        )

        # For binary classification, average precision is the
        # standard summary of the precision-recall curve.
        probability_metrics["pr_auc"] = float(
            average_precision_score(
                y_true,
                y_score,
            )
        )

        return probability_metrics

    @staticmethod
    def _get_positive_scores(
        model,
        X_test: pd.DataFrame,
    ) -> np.ndarray | None:
        """
        Obtain scores for the positive class.

        Preference:
            1. predict_proba
            2. decision_function
        """

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                X_test
            )

            if probabilities.ndim != 2:
                return None

            classes = list(
                getattr(
                    model,
                    "classes_",
                    [],
                )
            )

            if 1 not in classes:
                return None

            positive_index = classes.index(1)

            return np.asarray(
                probabilities[
                    :,
                    positive_index,
                ],
                dtype=float,
            )

        if hasattr(model, "decision_function"):
            scores = model.decision_function(
                X_test
            )

            scores = np.asarray(
                scores,
                dtype=float,
            )

            if scores.ndim == 1:
                return scores

            classes = list(
                getattr(
                    model,
                    "classes_",
                    [],
                )
            )

            if 1 not in classes:
                return None

            positive_index = classes.index(1)

            return scores[
                :,
                positive_index,
            ]

        return None

    @staticmethod
    def _value_counts(
        values: np.ndarray,
    ) -> dict[str, int]:
        """Return binary label counts in serializable form."""

        counts = {
            str(label): int(
                np.sum(values == label)
            )
            for label in [0, 1]
        }

        return counts

    @staticmethod
    def _safe_divide(
        numerator: int,
        denominator: int,
    ) -> float:
        """Perform division safely."""

        if denominator == 0:
            return 0.0

        return float(
            numerator / denominator
        )

    def _log_report(
        self,
        report: dict[str, Any],
    ) -> None:
        """Write the evaluation summary to the log."""

        metrics = report["metrics"]
        matrix = metrics["confusion_matrix"]

        logger.info("=" * 60)
        logger.info("MODEL EVALUATION")
        logger.info("=" * 60)

        logger.info(
            "Dataset             : %s",
            report["dataset_name"],
        )

        logger.info(
            "Model               : %s",
            report["model_name"],
        )

        logger.info(
            "Test samples        : %d",
            report["test_samples"],
        )

        logger.info(
            "Actual distribution : %s",
            report["actual_distribution"],
        )

        logger.info(
            "Predicted distribution: %s",
            report["predicted_distribution"],
        )

        logger.info(
            "Accuracy            : %.6f",
            metrics["accuracy"],
        )

        logger.info(
            "Balanced accuracy   : %.6f",
            metrics["balanced_accuracy"],
        )

        logger.info(
            "Precision           : %.6f",
            metrics["precision"],
        )

        logger.info(
            "Recall              : %.6f",
            metrics["recall"],
        )

        logger.info(
            "F1                  : %.6f",
            metrics["f1"],
        )

        logger.info(
            "Specificity         : %.6f",
            metrics["specificity"],
        )

        logger.info(
            "ROC-AUC             : %s",
            self._format_optional_metric(
                metrics["roc_auc"]
            ),
        )

        logger.info(
            "PR-AUC              : %s",
            self._format_optional_metric(
                metrics["pr_auc"]
            ),
        )

        logger.info(
            "Confusion matrix    : "
            "TN=%d FP=%d FN=%d TP=%d",
            matrix["true_negative"],
            matrix["false_positive"],
            matrix["false_negative"],
            matrix["true_positive"],
        )

    def _save_report(
        self,
        report: dict[str, Any],
    ) -> Path:
        """Save one evaluation report per dataset and model."""

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        safe_dataset_name = self._safe_name(
            self.dataset_name
        )

        safe_model_name = self._safe_name(
            report["model_name"]
        )

        output_path = (
            self.output_directory
            / (
                f"{safe_dataset_name}_"
                f"{safe_model_name}_evaluation.json"
            )
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(
            "Model evaluation saved to: %s",
            output_path,
        )

        return output_path

    @staticmethod
    def _safe_name(
        value: str,
    ) -> str:
        """Convert a display name to a filename-safe value."""

        return (
            value.strip()
            .lower()
            .replace(" ", "_")
            .replace(".", "_")
            .replace("+", "_plus_")
            .replace("/", "_")
        )

    @staticmethod
    def _format_optional_metric(
        value: float | None,
    ) -> str:
        if value is None:
            return "N/A"

        return f"{value:.6f}"