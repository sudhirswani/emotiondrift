from __future__ import annotations

from pathlib import Path
from typing import Any
import re
import matplotlib

# Use a non-interactive backend suitable for automated tests
# and headless environments.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.inspection import permutation_importance

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class FeatureImportanceAnalyzer:
    """
    Computes feature importance for trained classifiers.

    Logistic Regression:
        Absolute coefficient magnitude.

    Random Forest:
        Permutation importance.

    Outputs:
        CSV
        PNG
    """

    def __init__(
        self,
        output_directory: str | None = None,
    ) -> None:

        self.output_directory = Path(
            output_directory
            or Config.get(
                "feature_importance.output_directory",
                "data/reports/feature_importance",
            )
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def _safe_filename(
        value: str,
    ) -> str:
        """
        Convert a display value into a stable filename-safe string.
        """

        normalized = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            value.strip().lower(),
        )

        return normalized.strip("_")

    def analyze(
        self,
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        dataset_name: str,
        feature_set: str,
        model_name: str,
    ) -> pd.DataFrame:

        logger.info("=" * 70)
        logger.info("Feature Importance")
        logger.info("Dataset     : %s", dataset_name)
        logger.info("Feature Set : %s", feature_set)
        logger.info("Model       : %s", model_name)
        logger.info("=" * 70)

        if hasattr(
            model,
            "coef_",
        ):
            coefficients = model.coef_[0]

            feature_standard_deviation = (
                X.std(
                    axis=0,
                    ddof=0,
                )
                .fillna(0.0)
                .to_numpy()
            )

            # Scale-adjusted Logistic Regression importance.
            #
            # This represents the coefficient effect associated with
            # a one-standard-deviation change in each feature.
            scaled_importance = (
                coefficients
                * feature_standard_deviation
            )

            df = pd.DataFrame(
                {
                    "feature": X.columns,
                    "importance": coefficients,
                    "scaled_importance": (
                        scaled_importance
                    ),
                }
            )

            df["absolute_importance"] = (
                df["scaled_importance"].abs()
            )

            method = (
                "scale-adjusted coefficient"
            )

        else:
            result = permutation_importance(
                model,
                X,
                y,
                n_repeats=20,
                random_state=42,
                scoring="average_precision",
            )

            df = pd.DataFrame(
                {
                    "feature": X.columns,
                    "importance": (
                        result.importances_mean
                    ),
                    "importance_std": (
                        result.importances_std
                    ),
                }
            )

            # Negative permutation importance should not be converted
            # into positive evidence of feature usefulness.
            #
            # Preserve the raw value in 'importance', but use only its
            # positive component for ranking and normalization.
            df["positive_importance"] = (
                df["importance"]
                .clip(lower=0.0)
            )

            df["absolute_importance"] = (
                df["positive_importance"]
            )

            method = (
                "permutation importance"
            )

        total = float(
            df["absolute_importance"].sum()
        )

        if total > 0:
            df["normalized_importance"] = (
                df["absolute_importance"]
                / total
                * 100.0
            )
        else:
            df["normalized_importance"] = 0.0

        df = (
            df.sort_values(
                "absolute_importance",
                ascending=False,
            )
            .reset_index(
                drop=True
            )
        )

        df.insert(
            0,
            "rank",
            range(
                1,
                len(df) + 1,
            ),
        )

        self._save_csv(
            df,
            dataset_name,
            feature_set,
            model_name,
        )

        self._save_plot(
            df,
            dataset_name,
            feature_set,
            model_name,
            method,
        )

        if not df.empty:
            logger.info(
                "Top feature: %s",
                df.iloc[0]["feature"],
            )

        return df

    def _save_csv(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        feature_set: str,
        model_name: str,
    ) -> None:

        filename = (
            f"{self._safe_filename(dataset_name)}_"
            f"{feature_set}_"
            f"{self._safe_filename(model_name)}.csv"
        )

        path = (
            self.output_directory
            / filename
        )

        df.to_csv(
            path,
            index=False,
        )

        logger.info(
            "Saved feature importance: %s",
            path,
        )

    def _save_plot(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        feature_set: str,
        model_name: str,
        method: str,
    ) -> None:

        top = (
            df.head(15)
            .sort_values(
                "absolute_importance"
            )
        )

        plt.figure(
            figsize=(9, 6)
        )

        plt.barh(
            top["feature"],
            top["absolute_importance"],
        )

        plt.title(
            f"{dataset_name}\n"
            f"{feature_set.title()} Features — "
            f"{model_name}\n"
            f"{method}"
        )

        plt.xlabel(
            "Scale-adjusted importance"
            if method == "scale-adjusted coefficient"
            else "Positive permutation importance"
        )

        plt.ylabel(
            "Feature"
        )

        plt.tight_layout()

        filename = (
            f"{self._safe_filename(dataset_name)}_"
            f"{feature_set}_"
            f"{self._safe_filename(model_name)}.png"
        )

        path = (
            self.output_directory
            / filename
        )

        plt.savefig(
            path,
            dpi=300,
        )

        plt.close()

        logger.info(
            "Saved plot: %s",
            path,
        )