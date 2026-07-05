from pathlib import Path

import joblib
import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger


class Predictor:
    """
    Load a trained model and perform predictions on engineered features.
    """

    def __init__(self) -> None:

        self.logger = Logger.get_logger(__name__)
        self.config = Config()

        self.model_path = Path(
            self.config.get("paths.trained_model")
        )

        self.feature_path = Path(
            self.config.get("paths.timeline_features")
        )

        self.prediction_path = Path(
            self.config.get("paths.predictions")
        )

        self.prediction_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model = None
        self.metadata = None 

    def load_features(self) -> pd.DataFrame:
        """
        Load engineered features.
        """

        if not self.feature_path.exists():
            raise FileNotFoundError(
                f"Features not found: {self.feature_path}"
            )

        self.logger.info(
            "Loading features from %s",
            self.feature_path,
        )

        return pd.read_parquet(
            self.feature_path
        )
     
    def save_predictions(
        self,
        predictions: pd.DataFrame,
    ) -> None:
        """
        Save predictions.
        """

        predictions.to_csv(
            self.prediction_path,
            index=False,
        )

        self.logger.info(
            "Predictions saved to %s",
            self.prediction_path,
        )

    def run(self):
        """
        Execute the complete prediction workflow.
        """

        self.logger.info("=" * 60)
        self.logger.info("Prediction Started")
        self.logger.info("=" * 60)

        self.load_model()

        features = self.load_features()

        features = self.prepare_features(features)

        predictions = self.predict(features)

        probabilities = self.predict_proba(features)

        results = pd.concat(
            [
                features,
                predictions,
                probabilities,
            ],
            axis=1,
        )

        self.save_predictions(results)

        self.logger.info("=" * 60)
        self.logger.info("Prediction Finished")
        self.logger.info("=" * 60)
        return results
    
    def load_model(self) -> None:
        """
        Load the trained model and its metadata.
        """

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        model_package = joblib.load(
            self.model_path
        )

        self.model = model_package["model"]
        self.metadata = model_package["metadata"]

        self.logger.info(
            "Loaded '%s' model.",
            self.metadata["model_name"],
        )

    def validate_features(
        self,
        X: pd.DataFrame,
    ) -> None:
        """
        Validate that input features match those used during training.
        """

        expected_features = self.metadata["feature_columns"]
        received_features = X.columns.tolist()

        if expected_features != received_features:

            missing = sorted(
                set(expected_features) - set(received_features)
            )

            extra = sorted(
                set(received_features) - set(expected_features)
            )

            message = (
                "Input feature mismatch.\n"
                f"Missing features: {missing}\n"
                f"Unexpected features: {extra}"
            )

            raise ValueError(message)
        
    def prepare_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Prepare inference features to match the trained model.
        """

        expected_features = self.metadata["feature_columns"]

        missing = [
            column
            for column in expected_features
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required features: {missing}"
            )

        # Select only the columns used during training,
        # in the exact same order.
        return df[expected_features]

    def predict(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Predict intervention labels.

        Parameters
        ----------
        X : pd.DataFrame
            Engineered feature dataframe.

        Returns
        -------
        pd.DataFrame
            Prediction dataframe.
        """

        if self.model is None:
            self.load_model()

        self.validate_features(X)

        predictions = self.model.predict(X)

        return pd.DataFrame(
            {
                "prediction": predictions,
            },
            index=X.index,
        )

    def predict_proba(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Predict intervention probabilities.

        Parameters
        ----------
        X : pd.DataFrame
            Engineered feature dataframe.

        Returns
        -------
        pd.DataFrame
            Prediction probabilities.
        """

        if self.model is None:
            self.load_model()

        self.validate_features(X)

        if not hasattr(self.model, "predict_proba"):
            raise AttributeError(
                "Loaded model does not support probability prediction."
            )

        probabilities = self.model.predict_proba(X)

        return pd.DataFrame(
            {
                "probability_class_0": probabilities[:, 0],
                "probability_class_1": probabilities[:, 1],
            },
            index=X.index,
        )