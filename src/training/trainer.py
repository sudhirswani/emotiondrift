from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
from sklearn.model_selection import train_test_split

from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger
from src.utils.mlflow_manager import MLflowManager

from datetime import datetime
import sklearn


class Trainer:
    """
    Train and evaluate multiple classifiers for Emotion Drift Prediction.

    The trainer currently evaluates:

        - Logistic Regression
        - Random Forest

    The best-performing model (highest F1-score) is saved for inference.
    """

    TARGET_COLUMN = "intervention_worthy"

    NON_FEATURE_COLUMNS = [
        "timeline_id",
        "clean_text_sequence",
        TARGET_COLUMN,
    ]

    def __init__(self):

        self.logger = Logger.get_logger(__name__)
        self.config = Config()

        self.data_manager = DataManager()

        self.model_output_path = Path(
            self.config.get("paths.trained_model")
        )
        self.mlflow = MLflowManager()

    def load_data(self) -> pd.DataFrame:
        """
        Load the prepared training dataset.
        """

        dataset_path = self.config.get("paths.training_dataset")

        self.logger.info("Loading training dataset...")

        df = self.data_manager.load_parquet(dataset_path)

        self.logger.info("Loaded %d samples.", len(df))

        return df

    def prepare_features(self, df):
        """
        Split dataframe into features (X) and labels (y).
        """

        feature_columns = [
            column
            for column in df.columns
            if column not in self.NON_FEATURE_COLUMNS
        ]

        X = df[feature_columns]
        y = df[self.TARGET_COLUMN]

        self.logger.info(
            "Using %d feature columns.",
            len(feature_columns),
        )

        return X, y

    def split_data(self, X, y):

        self.logger.info("Performing train/test split...")

        return train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )

    def train_logistic_regression(self, X_train, y_train):

        self.logger.info("Training Logistic Regression...")

        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        )

        model.fit(X_train, y_train)

        return model

    def train_random_forest(self, X_train, y_train):

        self.logger.info("Training Random Forest...")

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )

        model.fit(X_train, y_train)

        return model

    def evaluate_model(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions,zero_division=0),
            "recall": recall_score(y_test, predictions,zero_division=0),
            "f1": f1_score(y_test, predictions,zero_division=0),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
            ),
            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        }

        return metrics

    def save_model(
        self,
        model,
        model_name: str,
        feature_columns: list[str],
    ) -> None:
        """
        Save the trained model together with metadata.
        """

        model_package = {
            "model": model,
            "metadata": {
                "model_name": model_name,
                "feature_columns": feature_columns,
                "target_column": self.TARGET_COLUMN,
                "training_timestamp": datetime.now().isoformat(),
                "sklearn_version": sklearn.__version__,
                "model_version": "1.0",
            },
        }

        joblib.dump(
            model_package,
            self.model_output_path,
        )

        self.logger.info(
            "Model saved to %s",
            self.model_output_path,
        )

    def log_metrics(self, model_name: str, metrics: dict) -> None:
        """
        Log evaluation metrics for a trained model.
        """

        self.logger.info("=" * 60)
        self.logger.info("Model: %s", model_name)
        self.logger.info("=" * 60)

        self.logger.info("Accuracy : %.4f", metrics["accuracy"])
        self.logger.info("Precision: %.4f", metrics["precision"])
        self.logger.info("Recall   : %.4f", metrics["recall"])
        self.logger.info("F1 Score : %.4f", metrics["f1"])
        
        self.logger.info(
            "Confusion Matrix:\n%s",
            metrics["confusion_matrix"],
        )
        self.logger.info("Classification Report:\n%s", metrics["classification_report"])

    def train(self):
        """
        Execute the complete model training workflow.
        """
        self.mlflow.start_run(run_name="Model Training")
        
        try:
            df = self.load_data()

            counts = df[self.TARGET_COLUMN].value_counts()

            for label, count in counts.items():
                self.logger.info(
                    "Class %s : %d",
                    label,
                    count
                )

            X, y = self.prepare_features(df)

            (
                X_train,
                X_test,
                y_train,
                y_test,
            ) = self.split_data(X, y)

            self.mlflow.log_params({
                "test_size": 0.20,
                "random_state": 42,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "feature_count": X_train.shape[1],
            })

            self.logger.info(
                "Training class distribution:\n%s",
                y_train.value_counts()
            )

            self.logger.info(
                "Testing class distribution:\n%s",
                y_test.value_counts()
            )

            models = {
                "Logistic Regression": self.train_logistic_regression(
                    X_train,
                    y_train,
                ),
                "Random Forest": self.train_random_forest(
                    X_train,
                    y_train,
                ),
            }

            all_metrics = {}

            best_model = None
            best_model_name = None
            best_metrics = None
            best_score = -1.0

            for model_name, model in models.items():

                self.mlflow.start_run(
                    run_name=model_name,
                    nested=True,
                )

                try:

                    # Log model hyperparameters
                    self.mlflow.log_params(
                        model.get_params()
                    )

                    # Evaluate model
                    metrics = self.evaluate_model(
                        model,
                        X_test,
                        y_test,
                    )

                    all_metrics[model_name] = metrics

                    # Log metrics to console
                    self.log_metrics(
                        model_name,
                        metrics,
                    )

                    # Log metrics to MLflow
                    self.mlflow.log_metrics(
                        metrics
                    )

                    # Select best model
                    if metrics["f1"] > best_score:

                        best_score = metrics["f1"]
                        best_model = model
                        best_model_name = model_name
                        best_metrics = metrics

                finally:

                    self.mlflow.end_run()

            self.save_model(
                best_model,
                best_model_name,
                feature_columns=X.columns.tolist(),
            )

            self.mlflow.log_model(
                best_model,
                name="trained_model",
            )

            self.logger.info(
                "Best model selected: %s (F1 = %.4f)",
                best_model_name,
                best_score,
            )
            
            self.mlflow.log_tags({
                "best_model": best_model_name,
                "dataset": "GoEmotions",
                "label_type": "Synthetic",
            })

        finally:

            self.mlflow.end_run()

        return {
            "best_model": best_model,
            "best_model_name": best_model_name,
            "best_metrics": best_metrics,
            "all_metrics": all_metrics,
        }