from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ThresholdOptimizer:
    """
    Select and evaluate binary classification thresholds.

    The optimizer operates on previously generated continuous
    prediction scores. It does not train classifiers.

    Supported objectives:

        f1
        balanced_accuracy
        precision
        recall
        utility

    Utility objective:

        utility =
            true_positive_value * TP
            - false_positive_cost * FP
            - false_negative_cost * FN
    """

    VALID_OBJECTIVES = {
        "f1",
        "balanced_accuracy",
        "precision",
        "recall",
        "utility",
    }

    def __init__(
        self,
        objective: str | None = None,
        minimum_precision: float | None = None,
        minimum_recall: float | None = None,
        true_positive_value: float | None = None,
        false_positive_cost: float | None = None,
        false_negative_cost: float | None = None,
        output_directory: str | Path | None = None,
    ) -> None:
        self.objective = str(
            objective
            if objective is not None
            else Config.get(
                "threshold_optimization.objective",
                "f1",
            )
        ).lower()

        self.minimum_precision = float(
            minimum_precision
            if minimum_precision is not None
            else Config.get(
                "threshold_optimization.minimum_precision",
                0.0,
            )
        )

        self.minimum_recall = float(
            minimum_recall
            if minimum_recall is not None
            else Config.get(
                "threshold_optimization.minimum_recall",
                0.0,
            )
        )

        self.true_positive_value = float(
            true_positive_value
            if true_positive_value is not None
            else Config.get(
                "threshold_optimization.true_positive_value",
                1.0,
            )
        )

        self.false_positive_cost = float(
            false_positive_cost
            if false_positive_cost is not None
            else Config.get(
                "threshold_optimization.false_positive_cost",
                0.05,
            )
        )

        self.false_negative_cost = float(
            false_negative_cost
            if false_negative_cost is not None
            else Config.get(
                "threshold_optimization.false_negative_cost",
                1.0,
            )
        )

        configured_output = (
            output_directory
            if output_directory is not None
            else Config.get(
                "threshold_optimization.output_directory",
                "data/reports/threshold_optimization",
            )
        )

        self.output_directory = Path(
            configured_output
        )

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if self.objective not in self.VALID_OBJECTIVES:
            raise ValueError(
                "Unsupported threshold objective: "
                f"'{self.objective}'. Expected one of: "
                f"{sorted(self.VALID_OBJECTIVES)}"
            )

        for name, value in {
            "minimum_precision": self.minimum_precision,
            "minimum_recall": self.minimum_recall,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must be between 0 and 1."
                )

        for name, value in {
            "true_positive_value": self.true_positive_value,
            "false_positive_cost": self.false_positive_cost,
            "false_negative_cost": self.false_negative_cost,
        }.items():
            if value < 0.0:
                raise ValueError(
                    f"{name} cannot be negative."
                )

    @staticmethod
    def _safe_name(
        value: str,
    ) -> str:
        normalized = "".join(
            character.lower()
            if character.isalnum()
            else "_"
            for character in value.strip()
        )

        while "__" in normalized:
            normalized = normalized.replace(
                "__",
                "_",
            )

        return normalized.strip("_")

    @staticmethod
    def _validate_inputs(
        y_true: pd.Series,
        y_score: pd.Series,
    ) -> tuple[pd.Series, pd.Series]:
        y_true = pd.Series(
            y_true
        ).reset_index(drop=True)

        y_score = pd.Series(
            y_score,
            dtype=float,
        ).reset_index(drop=True)

        if len(y_true) != len(y_score):
            raise ValueError(
                "y_true and y_score must contain the same "
                "number of samples."
            )

        if y_true.empty:
            raise ValueError(
                "Threshold optimisation input is empty."
            )

        unique_labels = set(
            y_true.unique().tolist()
        )

        if unique_labels != {0, 1}:
            raise ValueError(
                "Threshold optimisation requires binary labels "
                f"0 and 1. Found: {sorted(unique_labels)}"
            )

        if y_score.isna().any():
            raise ValueError(
                "Prediction scores contain missing values."
            )

        if (
            (y_score < 0.0)
            | (y_score > 1.0)
        ).any():
            raise ValueError(
                "Prediction scores must be probabilities between "
                "0 and 1."
            )

        return y_true, y_score

    @staticmethod
    def calculate_metrics(
        y_true: pd.Series,
        y_score: pd.Series,
        threshold: float,
    ) -> dict[str, float | int]:
        """
        Calculate threshold-dependent classification metrics.
        """

        predictions = (
            y_score >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        specificity = (
            float(tn / (tn + fp))
            if (tn + fp) > 0
            else 0.0
        )

        return {
            "threshold": float(threshold),
            "test_samples": int(len(y_true)),
            "actual_positive": int(
                (y_true == 1).sum()
            ),
            "predicted_positive": int(
                predictions.sum()
            ),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "accuracy": float(
                accuracy_score(
                    y_true,
                    predictions,
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(
                    y_true,
                    predictions,
                )
            ),
            "precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                )
            ),
            "specificity": specificity,
        }

    def _utility(
        self,
        metrics: dict[str, float | int],
    ) -> float:
        return float(
            self.true_positive_value
            * int(metrics["true_positive"])
            - self.false_positive_cost
            * int(metrics["false_positive"])
            - self.false_negative_cost
            * int(metrics["false_negative"])
        )

    def _objective_value(
        self,
        metrics: dict[str, float | int],
    ) -> float:
        if self.objective == "utility":
            return self._utility(
                metrics
            )

        return float(
            metrics[self.objective]
        )

    def build_threshold_table(
        self,
        y_true: pd.Series,
        y_score: pd.Series,
    ) -> pd.DataFrame:
        """
        Evaluate all meaningful probability thresholds.

        Threshold candidates include:

            0.0
            all unique prediction scores
            0.5
            1.0
        """

        y_true, y_score = self._validate_inputs(
            y_true,
            y_score,
        )

        candidate_thresholds = np.unique(
            np.concatenate(
                [
                    np.array(
                        [
                            0.0,
                            0.5,
                            1.0,
                        ]
                    ),
                    y_score.to_numpy(),
                ]
            )
        )

        rows = []

        for threshold in candidate_thresholds:
            metrics = self.calculate_metrics(
                y_true=y_true,
                y_score=y_score,
                threshold=float(threshold),
            )

            metrics["utility"] = self._utility(
                metrics
            )

            metrics["objective_value"] = (
                self._objective_value(
                    metrics
                )
            )

            metrics["meets_constraints"] = bool(
                metrics["precision"]
                >= self.minimum_precision
                and metrics["recall"]
                >= self.minimum_recall
            )

            rows.append(
                metrics
            )

        return (
            pd.DataFrame(rows)
            .sort_values("threshold")
            .reset_index(drop=True)
        )

    def select_threshold(
        self,
        threshold_table: pd.DataFrame,
    ) -> pd.Series:
        """
        Select the best threshold from validation results.

        Tie-breaking order:

        1. Higher objective value
        2. Higher recall
        3. Higher precision
        4. Threshold closest to 0.5
        """

        if threshold_table.empty:
            raise ValueError(
                "Threshold table is empty."
            )

        eligible = threshold_table[
            threshold_table[
                "meets_constraints"
            ]
        ].copy()

        if eligible.empty:
            raise ValueError(
                "No threshold satisfies the configured minimum "
                "precision and recall constraints."
            )

        eligible["distance_from_default"] = (
            eligible["threshold"]
            - 0.5
        ).abs()

        selected = (
            eligible.sort_values(
                [
                    "objective_value",
                    "recall",
                    "precision",
                    "distance_from_default",
                ],
                ascending=[
                    False,
                    False,
                    False,
                    True,
                ],
            )
            .iloc[0]
            .drop(
                labels=[
                    "distance_from_default"
                ]
            )
        )

        return selected

    def optimize(
        self,
        y_true: pd.Series,
        y_score: pd.Series,
    ) -> tuple[
        float,
        pd.DataFrame,
        pd.Series,
    ]:
        """
        Build the validation threshold table and select the
        optimum threshold.
        """

        table = self.build_threshold_table(
            y_true=y_true,
            y_score=y_score,
        )

        selected = self.select_threshold(
            table
        )

        threshold = float(
            selected["threshold"]
        )

        logger.info(
            "Selected threshold %.6f using objective=%s "
            "with precision=%.6f recall=%.6f f1=%.6f",
            threshold,
            self.objective,
            selected["precision"],
            selected["recall"],
            selected["f1"],
        )

        return threshold, table, selected

    def compare_thresholds(
        self,
        y_true: pd.Series,
        y_score: pd.Series,
        optimized_threshold: float,
        default_threshold: float = 0.5,
    ) -> pd.DataFrame:
        """
        Compare the default and validation-optimised thresholds
        on an independent test set.
        """

        y_true, y_score = self._validate_inputs(
            y_true,
            y_score,
        )

        rows = []

        for threshold_type, threshold in [
            (
                "default",
                default_threshold,
            ),
            (
                "optimized",
                optimized_threshold,
            ),
        ]:
            metrics = self.calculate_metrics(
                y_true=y_true,
                y_score=y_score,
                threshold=float(threshold),
            )

            metrics["threshold_type"] = (
                threshold_type
            )

            metrics["utility"] = self._utility(
                metrics
            )

            rows.append(
                metrics
            )

        columns = [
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
        ]

        return pd.DataFrame(
            rows
        )[columns]

    def save_results(
        self,
        validation_table: pd.DataFrame,
        selected_threshold: pd.Series,
        test_comparison: pd.DataFrame,
        dataset_name: str,
        feature_set: str,
        model_name: str,
    ) -> dict[str, Path]:
        """
        Save threshold tables and a validation PR-curve plot.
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

        validation_path = (
            self.output_directory
            / f"{base_name}_threshold_search.csv"
        )

        selected_path = (
            self.output_directory
            / f"{base_name}_selected_threshold.csv"
        )

        comparison_path = (
            self.output_directory
            / f"{base_name}_threshold_comparison.csv"
        )

        plot_path = (
            self.output_directory
            / f"{base_name}_threshold_tradeoff.png"
        )

        validation_table.to_csv(
            validation_path,
            index=False,
        )

        selected_threshold.to_frame().T.to_csv(
            selected_path,
            index=False,
        )

        test_comparison.to_csv(
            comparison_path,
            index=False,
        )

        figure, axis = plt.subplots(
            figsize=(9, 6)
        )

        axis.plot(
            validation_table["threshold"],
            validation_table["precision"],
            label="Precision",
        )

        axis.plot(
            validation_table["threshold"],
            validation_table["recall"],
            label="Recall",
        )

        axis.plot(
            validation_table["threshold"],
            validation_table["f1"],
            label="F1",
        )

        axis.axvline(
            float(
                selected_threshold[
                    "threshold"
                ]
            ),
            linestyle="--",
            label="Selected threshold",
        )

        axis.axvline(
            0.5,
            linestyle=":",
            label="Default threshold",
        )

        axis.set_title(
            f"{dataset_name}\n"
            f"{feature_set.title()} — {model_name}\n"
            "Validation threshold trade-off"
        )

        axis.set_xlabel(
            "Decision threshold"
        )

        axis.set_ylabel(
            "Metric value"
        )

        axis.set_xlim(
            0.0,
            1.0,
        )

        axis.set_ylim(
            0.0,
            1.05,
        )

        axis.grid(
            axis="both",
            alpha=0.3,
        )

        axis.legend()

        figure.tight_layout()

        figure.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

        logger.info(
            "Saved threshold optimisation reports to: %s",
            self.output_directory,
        )

        return {
            "validation_table": validation_path,
            "selected_threshold": selected_path,
            "test_comparison": comparison_path,
            "tradeoff_plot": plot_path,
        }