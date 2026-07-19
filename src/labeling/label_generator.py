"""
Label Generator

Generates synthetic labels for emotion drift prediction.

The labels are created using a rule-based approach based on the engineered
features. These labels are intended for validating the machine learning
pipeline and will later be replaced by real annotated labels.
"""

import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger
from src.utils.pipeline_control import PipelineControl
logger = Logger.get_logger(__name__)


class LabelGenerator:
    """
    Generates synthetic labels from engineered features.
    """

    def __init__(
        self,
        drift_threshold: float | None = None,
        flow_variability_threshold: float | None = None,
        coping_threshold: int | None = None,
        distress_threshold: int | None = None,
    ):
        """
        Initialize labeling thresholds.

        Explicit values are used when supplied. Otherwise, values
        are loaded from the standard labeling configuration.
        """

        self.drift_threshold = (
            float(drift_threshold)
            if drift_threshold is not None
            else Config.get(
                "labeling.drift_threshold"
            )
        )

        self.flow_variability_threshold = (
            float(flow_variability_threshold)
            if flow_variability_threshold is not None
            else Config.get(
                "labeling.flow_variability_threshold"
            )
        )

        self.coping_threshold = (
            int(coping_threshold)
            if coping_threshold is not None
            else Config.get(
                "labeling.coping_threshold"
            )
        )

        self.distress_threshold = (
            int(distress_threshold)
            if distress_threshold is not None
            else Config.get(
                "labeling.distress_threshold"
            )
        )

        for name, value in {
            "drift_threshold": self.drift_threshold,
            "flow_variability_threshold": (
                self.flow_variability_threshold
            ),
            "coping_threshold": self.coping_threshold,
            "distress_threshold": self.distress_threshold,
        }.items():
            if value is None:
                raise ValueError(
                    f"Missing configuration: labeling.{name}"
                )

        if self.drift_threshold < 0:
            raise ValueError(
                "drift_threshold cannot be negative."
            )

        if self.flow_variability_threshold < 0:
            raise ValueError(
                "flow_variability_threshold cannot be negative."
            )

        if self.coping_threshold < 0:
            raise ValueError(
                "coping_threshold cannot be negative."
            )

        if self.distress_threshold < 0:
            raise ValueError(
                "distress_threshold cannot be negative."
            )

    def _calculate_label(self, row: pd.Series) -> int:
        """
        Calculate the intervention label for a single timeline.

        Parameters
        ----------
        row : pd.Series
            A row containing engineered features.

        Returns
        -------
        int
            1 if intervention is recommended, otherwise 0.
        """

        if (
            row["drift_score"] >= self.drift_threshold
            and row["flow_variability"] >= self.flow_variability_threshold
            and row["distress_count"] >= self.distress_threshold
            and row["coping_count"] <= self.coping_threshold
        ):
            return 1

        return 0

    def generate(
        self,
        feature_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate synthetic labels for all timelines.

        Parameters
        ----------
        feature_df : pd.DataFrame
            DataFrame containing engineered features.

        Returns
        -------
        pd.DataFrame
            DataFrame with an additional
            'intervention_worthy' column.
        """

        logger.info("Generating synthetic intervention labels...")

        required_columns = [
            "drift_score",
            "flow_variability",
            "coping_count",
            "distress_count",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in feature_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        labeled_df = feature_df.copy()

        PipelineControl.check_stop(
            "before label generation"
        )

        labeled_df["intervention_worthy"] = (
            labeled_df.apply(
                self._calculate_label,
                axis=1,
            )
        )

        PipelineControl.check_stop(
            "after label generation"
        )

        positive_labels = (
            labeled_df["intervention_worthy"] == 1
        ).sum()

        negative_labels = (
            labeled_df["intervention_worthy"] == 0
        ).sum()

        logger.info(
            "Generated %d positive labels and %d negative labels.",
            positive_labels,
            negative_labels,
        )

        logger.info("Label generation completed successfully.")

        return labeled_df