import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class TrainingDatasetAnalyzer:
    """
    Analyse whether a labeled dataset is suitable for supervised training.

    The analyzer does not modify the dataset. It calculates the target
    distribution, estimates train/test class counts, records warnings,
    and blocks training when a valid split is impossible.
    """

    def __init__(
        self,
        target_column: str = "intervention_worthy",
        dataset_name: str = "unknown",
    ):
        self.target_column = target_column
        self.dataset_name = dataset_name

        self.test_size = float(
            Config.get(
                "training.test_size",
                0.20,
            )
        )

        self.minimum_positive_warning = int(
            Config.get(
                "training_analysis.minimum_positive_warning",
                30,
            )
        )

        self.minimum_test_positive_warning = int(
            Config.get(
                "training_analysis.minimum_test_positive_warning",
                10,
            )
        )

        self.output_directory = Path(
            Config.get(
                "training_analysis.output_directory",
                "data/reports/training_analysis",
            )
        )

    def analyze(
        self,
        dataframe: pd.DataFrame,
    ) -> dict[str, Any]:
        """
        Analyse the target distribution and return a serializable report.

        Raises:
            KeyError:
                If the target column is missing.

            ValueError:
                If the target contains missing values, only one class,
                or a class with fewer than two samples.
        """

        self._validate_dataframe(dataframe)

        target = dataframe[self.target_column]

        class_counts = (
            target.value_counts(dropna=False)
            .sort_index()
        )

        total_samples = int(len(dataframe))
        negative_count = int(
            class_counts.get(0, 0)
        )
        positive_count = int(
            class_counts.get(1, 0)
        )

        positive_rate = (
            positive_count / total_samples
            if total_samples > 0
            else 0.0
        )

        estimated_split = self._estimate_split_counts(
            class_counts
        )

        warnings = self._build_warnings(
            total_samples=total_samples,
            positive_count=positive_count,
            positive_rate=positive_rate,
            estimated_test_positive=estimated_split[
                "test"
            ].get("1", 0),
        )

        eligibility = self._determine_eligibility(
            class_counts=class_counts,
            estimated_split=estimated_split,
        )

        report = {
            "dataset_name": self.dataset_name,
            "target_column": self.target_column,
            "generated_at": datetime.now().isoformat(),
            "total_samples": total_samples,
            "class_counts": {
                str(label): int(count)
                for label, count in class_counts.items()
            },
            "negative_count": negative_count,
            "positive_count": positive_count,
            "positive_rate": positive_rate,
            "positive_percentage": positive_rate * 100,
            "test_size": self.test_size,
            "estimated_split": estimated_split,
            "eligibility": eligibility,
            "warnings": warnings,
        }

        self._log_report(report)
        self._save_report(report)

        self._raise_if_not_trainable(
            report
        )

        return report

    def _validate_dataframe(
        self,
        dataframe: pd.DataFrame,
    ) -> None:
        """Validate the input dataset and target column."""

        if dataframe.empty:
            raise ValueError(
                "Training dataset is empty."
            )

        if self.target_column not in dataframe.columns:
            raise KeyError(
                f"Target column '{self.target_column}' "
                "was not found in the training dataset. "
                f"Available columns: "
                f"{dataframe.columns.tolist()}"
            )

        missing_count = int(
            dataframe[self.target_column]
            .isna()
            .sum()
        )

        if missing_count > 0:
            raise ValueError(
                f"Target column '{self.target_column}' "
                f"contains {missing_count} missing value(s)."
            )

        valid_labels = set(
            dataframe[self.target_column]
            .unique()
            .tolist()
        )

        unexpected_labels = (
            valid_labels - {0, 1}
        )

        if unexpected_labels:
            raise ValueError(
                f"Target column '{self.target_column}' "
                "must contain binary labels 0 and 1. "
                f"Unexpected values: "
                f"{sorted(unexpected_labels)}"
            )

    def _estimate_split_counts(
        self,
        class_counts: pd.Series,
    ) -> dict[str, dict[str, int]]:
        """
        Estimate class counts produced by a stratified train/test split.

        This is an estimate for reporting. Scikit-learn determines the
        exact allocation during train_test_split.
        """

        train_counts: dict[str, int] = {}
        test_counts: dict[str, int] = {}

        for label, raw_count in class_counts.items():
            count = int(raw_count)

            test_count = int(
                math.ceil(
                    count * self.test_size
                )
            )

            test_count = min(
                test_count,
                count,
            )

            train_count = (
                count - test_count
            )

            train_counts[str(label)] = train_count
            test_counts[str(label)] = test_count

        return {
            "train": train_counts,
            "test": test_counts,
        }

    def _determine_eligibility(
        self,
        class_counts: pd.Series,
        estimated_split: dict[str, dict[str, int]],
    ) -> dict[str, Any]:
        """Determine whether the dataset can be split and trained."""

        number_of_classes = int(
            len(class_counts)
        )

        minority_count = int(
            class_counts.min()
        )

        train_counts = (
            estimated_split["train"]
        )

        test_counts = (
            estimated_split["test"]
        )

        all_train_classes_present = all(
            count >= 1
            for count in train_counts.values()
        )

        all_test_classes_present = all(
            count >= 1
            for count in test_counts.values()
        )

        trainable = (
            number_of_classes >= 2
            and minority_count >= 2
            and all_train_classes_present
            and all_test_classes_present
        )

        if number_of_classes < 2:
            status = "single_class"
            reason = (
                "The target contains only one class."
            )
        elif minority_count < 2:
            status = "unsplittable_minority_class"
            reason = (
                "At least one class contains fewer than "
                "two samples."
            )
        elif not all_train_classes_present:
            status = "missing_train_class"
            reason = (
                "The estimated training split would not "
                "contain every class."
            )
        elif not all_test_classes_present:
            status = "missing_test_class"
            reason = (
                "The estimated test split would not "
                "contain every class."
            )
        else:
            status = "trainable"
            reason = (
                "The dataset can be split using stratification."
            )

        return {
            "trainable": trainable,
            "status": status,
            "reason": reason,
            "minority_class_count": minority_count,
            "all_train_classes_present": (
                all_train_classes_present
            ),
            "all_test_classes_present": (
                all_test_classes_present
            ),
        }

    def _build_warnings(
        self,
        total_samples: int,
        positive_count: int,
        positive_rate: float,
        estimated_test_positive: int,
    ) -> list[str]:
        """Create warnings about class imbalance and evaluation quality."""

        warnings: list[str] = []

        if positive_count < self.minimum_positive_warning:
            warnings.append(
                "The dataset contains only "
                f"{positive_count} positive sample(s). "
                "Standalone evaluation results may be unstable."
            )

        if (
            estimated_test_positive
            < self.minimum_test_positive_warning
        ):
            warnings.append(
                "The estimated test split contains only "
                f"{estimated_test_positive} positive sample(s). "
                "Recall, F1 and PR-AUC may vary substantially."
            )

        if (
            total_samples > 0
            and positive_rate < 0.01
        ):
            warnings.append(
                "The positive class represents less than 1% "
                "of the dataset. Accuracy will be misleading; "
                "prioritize precision, recall, F1, PR-AUC and "
                "balanced accuracy."
            )

        return warnings

    def _log_report(
        self,
        report: dict[str, Any],
    ) -> None:
        """Write the analysis summary to the project log."""

        logger.info("=" * 60)
        logger.info("TRAINING DATASET ANALYSIS")
        logger.info("=" * 60)

        logger.info(
            "Dataset                : %s",
            report["dataset_name"],
        )

        logger.info(
            "Total samples          : %d",
            report["total_samples"],
        )

        logger.info(
            "Class distribution     : %s",
            report["class_counts"],
        )

        logger.info(
            "Positive rate          : %.6f%%",
            report["positive_percentage"],
        )

        logger.info(
            "Estimated train classes: %s",
            report["estimated_split"]["train"],
        )

        logger.info(
            "Estimated test classes : %s",
            report["estimated_split"]["test"],
        )

        logger.info(
            "Eligibility status     : %s",
            report["eligibility"]["status"],
        )

        for warning in report["warnings"]:
            logger.warning(
                "Dataset warning: %s",
                warning,
            )

    def _save_report(
        self,
        report: dict[str, Any],
    ) -> Path:
        """Save the analysis report as JSON."""

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        safe_dataset_name = (
            self.dataset_name
            .strip()
            .lower()
            .replace(" ", "_")
            .replace(".", "_")
            .replace("+", "_plus_")
        )

        output_path = (
            self.output_directory
            / f"{safe_dataset_name}_training_analysis.json"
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
            "Training analysis saved to: %s",
            output_path,
        )

        return output_path

    @staticmethod
    def _raise_if_not_trainable(
        report: dict[str, Any],
    ) -> None:
        """Stop before classifier training when splitting is invalid."""

        eligibility = report["eligibility"]

        if eligibility["trainable"]:
            return

        raise ValueError(
            "Training dataset is not eligible for supervised "
            f"training. Status: {eligibility['status']}. "
            f"Reason: {eligibility['reason']} "
            f"Class counts: {report['class_counts']}."
        )