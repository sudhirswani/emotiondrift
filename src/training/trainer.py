from pathlib import Path

import joblib
import pandas as pd

from src.utils.pipeline_control import PipelineControl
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
from src.analysis.training_dataset_analyzer import (
    TrainingDatasetAnalyzer,
)
from src.evaluation.model_evaluator import (
    ModelEvaluator,
)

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
        "conversation_id",
        "dataset",
        "split",
        "clean_text_sequence",
        TARGET_COLUMN,
    ]

    VALID_FEATURE_SETS = {
        "static",
        "temporal",
        "lexical",
        "combined",
    }

    CONVERSATION_STATIC_FEATURES = {
        "final_intensity_score",
    }

    CONVERSATION_TEMPORAL_FEATURES = {
        "turn_count",
        "customer_turn_count",
        "drift_score",
        "max_drift",
        "drift_variance",
        "emotion_change_rate",
        "flow_variability",
        "mean_intensity",
        "max_intensity",
        "intensity_variance",
        "customer_mean_drift",
    }

    CONVERSATION_LEXICAL_FEATURES = {
        "coping_count",
        "distress_count",
    }

    TEXT_TEMPORAL_FEATURES = {
        "drift_score",
        "flow_variability",
    }

    TEXT_LEXICAL_FEATURES = {
        "coping_count",
        "distress_count",
    }

    def __init__(self, dataset_path=None, dataset_name="GoEmotions"):

        self.logger = Logger.get_logger(__name__)
        self.config = Config()
        self.log_mlflow_model = True
        self.data_manager = DataManager()
        self.dataset_path = dataset_path
        self.dataset_name = dataset_name

        self.model_output_path = Path(
            self.config.get("paths.trained_model")
        )
        self.test_size = self.config.get("training.test_size",0.20)
        self.random_state = self.config.get("training.random_state",42)

        self.feature_set = str(
            self.config.get(
                "training.feature_set",
                "combined",
            )
        ).lower()

        if self.feature_set not in self.VALID_FEATURE_SETS:
            raise ValueError(
                "Invalid training.feature_set: "
                f"'{self.feature_set}'. "
                "Expected one of: "
                f"{sorted(self.VALID_FEATURE_SETS)}"
            )
        
        self.dataset_analyzer = (
            TrainingDatasetAnalyzer(
                target_column=self.TARGET_COLUMN,
                dataset_name=self.dataset_name,
            )
        )
        self.model_evaluator = ModelEvaluator(
            dataset_name=self.dataset_name,
        )

        self.primary_metric = Config.get(
            "evaluation.primary_metric",
            "pr_auc",
        )
        self.mlflow = MLflowManager()

    def load_data(self) -> pd.DataFrame:
        """
        Load the prepared training dataset.
        """

        dataset_path = self.dataset_path or self.config.get("paths.training_dataset")

        self.logger.info("Loading training dataset...")

        df = self.data_manager.load_parquet(dataset_path)

        self.logger.info("Loaded %d samples.", len(df))

        return df
    
    @staticmethod
    def _step_number(column: str) -> int:
        """
        Extract the numeric part of a timeline step column.

        Example:
            step_10 -> 10
        """

        try:
            return int(column.split("_", maxsplit=1)[1])
        except (IndexError, ValueError) as error:
            raise ValueError(
                f"Invalid timeline step column: {column}"
            ) from error

    def _detect_text_static_features(
        self,
        available_columns: list[str],
    ) -> list[str]:
        """
        For the synthetic timeline pipeline, use only the final
        timeline step as the static baseline.
        """

        step_columns = [
            column
            for column in available_columns
            if column.startswith("step_")
        ]

        if not step_columns:
            return []

        final_step = max(
            step_columns,
            key=self._step_number,
        )

        return [final_step]

    def _select_feature_columns(
        self,
        df: pd.DataFrame,
    ) -> list[str]:
        """
        Select model features according to the configured
        experimental feature set.
        """

        if self.feature_set not in self.VALID_FEATURE_SETS:
            raise ValueError(
                f"Unsupported feature set: '{self.feature_set}'. "
                f"Expected one of: "
                f"{sorted(self.VALID_FEATURE_SETS)}"
            )

        available_columns = [
            column
            for column in df.columns
            if column not in self.NON_FEATURE_COLUMNS
        ]

        available_set = set(available_columns)

        text_static = set(
            self._detect_text_static_features(
                available_columns
            )
        )

        final_emotion_features = {
            column
            for column in available_columns
            if column.startswith("final_emotion_")
        }

        conversation_static = (
            self.CONVERSATION_STATIC_FEATURES
            & available_set
        ) | final_emotion_features

        static_features = (
            text_static
            | conversation_static
        )

        temporal_features = (
            self.CONVERSATION_TEMPORAL_FEATURES
            | self.TEXT_TEMPORAL_FEATURES
        ) & available_set

        lexical_features = (
            self.CONVERSATION_LEXICAL_FEATURES
            | self.TEXT_LEXICAL_FEATURES
        ) & available_set

        if self.feature_set == "static":
            selected = static_features

        elif self.feature_set == "temporal":
            selected = temporal_features

        elif self.feature_set == "lexical":
            selected = lexical_features

        else:
            selected = (
                static_features
                | temporal_features
                | lexical_features
            )

            # Preserve any existing numeric feature that does not yet
            # belong to an explicitly named group. This maintains
            # backward compatibility for combined experiments.
            selected |= available_set

        selected_columns = [
            column
            for column in available_columns
            if column in selected
        ]

        if not selected_columns:
            raise ValueError(
                "No feature columns were selected for feature set "
                f"'{self.feature_set}'. Available columns: "
                f"{available_columns}"
            )

        non_numeric = [
            column
            for column in selected_columns
            if not pd.api.types.is_numeric_dtype(
                df[column]
            )
        ]

        if non_numeric:
            raise ValueError(
                "Selected model features must be numeric. "
                f"Non-numeric columns found: {non_numeric}"
            )

        self.logger.info(
            "Feature set '%s' selected %d columns: %s",
            self.feature_set,
            len(selected_columns),
            selected_columns,
        )

        return selected_columns

    def prepare_features(
    self,
    df: pd.DataFrame,
    ):
        """
        Split the dataframe into the configured experimental
        feature set and target labels.
        """

        if self.TARGET_COLUMN not in df.columns:
            raise ValueError(
                f"Target column '{self.TARGET_COLUMN}' "
                "was not found in the training dataset."
            )

        feature_columns = self._select_feature_columns(
            df
        )

        X = df[feature_columns].copy()
        y = df[self.TARGET_COLUMN].copy()

        class_counts = y.value_counts()

        self.logger.info(
            "Target class distribution: %s",
            class_counts.to_dict(),
        )

        if y.nunique() < 2:
            raise ValueError(
                "Training requires at least two target classes, but "
                f"'{self.TARGET_COLUMN}' contains only: "
                f"{class_counts.to_dict()}. "
                "Review the label-generation thresholds or use a "
                "dataset containing both positive and negative samples."
            )

        self.logger.info(
            "Using %d feature columns for feature set '%s'.",
            len(feature_columns),
            self.feature_set,
        )

        return X, y

    def split_data(
        self,
        X,
        y,
    ):
        self.logger.info(
            "Performing stratified train/test split..."
        )

        return train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

    def train_logistic_regression(
        self,
        X_train,
        y_train,
    ):
        PipelineControl.check_stop(
            "before Logistic Regression training"
        )

        self.logger.info(
            "Training Logistic Regression..."
        )

        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        )

        model.fit(X_train, y_train)

        PipelineControl.check_stop(
            "after Logistic Regression training"
        )

        return model

    def train_random_forest(
        self,
        X_train,
        y_train,
    ):
        PipelineControl.check_stop(
            "before Random Forest training"
        )

        self.logger.info(
            "Training Random Forest..."
        )

        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )

        model.fit(
            X_train,
            y_train,
        )

        PipelineControl.check_stop(
            "after Random Forest training"
        )

        return model
    
    def evaluate_model(
        self,
        model,
        X_test,
        y_test,
        model_name: str,
    ):
        return self.model_evaluator.evaluate(
            model=model,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
        )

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
                "feature_set": self.feature_set,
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

            self.logger.info(
                "Training label distribution: %s",
                df["intervention_worthy"]
                .value_counts(dropna=False)
                .to_dict(),
            )

            PipelineControl.check_stop(
                "after loading training data"
            )

            df = self.load_data()

            analysis_report = (
                self.dataset_analyzer.analyze(df)
            )

            X, y = self.prepare_features(df)

            (
                X_train,
                X_test,
                y_train,
                y_test,
            ) = self.split_data(X, y)

            self.mlflow.log_params(
                {
                    "feature_set": self.feature_set,
                    "test_size": self.test_size,
                    "random_state": self.random_state,
                    "train_samples": len(X_train),
                    "test_samples": len(X_test),
                    "feature_count": X_train.shape[1],
                    "total_positive_samples": (
                        analysis_report["positive_count"]
                    ),
                    "positive_rate": (
                        analysis_report["positive_rate"]
                    ),
                    "dataset_eligibility": (
                        analysis_report[
                            "eligibility"
                        ]["status"]
                    ),
                }
            )

            self.logger.info(
                "Training class distribution:\n%s",
                y_train.value_counts()
            )

            self.logger.info(
                "Testing class distribution:\n%s",
                y_test.value_counts()
            )

            PipelineControl.check_stop(
                "before classifier training"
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

            evaluation_results = {}

            for model_name, model in models.items():
                PipelineControl.check_stop(
                    f"before evaluating {model_name}"
                )

                self.logger.info(
                    "Creating evaluation report for: %s",
                    model_name,
                )

                self.mlflow.start_run(
                    run_name=model_name,
                    nested=True,
                )

                try:
                    report = self.model_evaluator.evaluate(
                        model=model,
                        X_test=X_test,
                        y_test=y_test,
                        model_name=model_name,
                    )

                    evaluation_results[model_name] = report

                    metrics = report["metrics"]

                    mlflow_metrics = {
                        "accuracy": metrics["accuracy"],
                        "balanced_accuracy": (
                            metrics["balanced_accuracy"]
                        ),
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1": metrics["f1"],
                        "specificity": metrics["specificity"],
                        "false_positive_rate": (
                            metrics["false_positive_rate"]
                        ),
                        "false_negative_rate": (
                            metrics["false_negative_rate"]
                        ),
                        "true_negative": (
                            metrics["confusion_matrix"][
                                "true_negative"
                            ]
                        ),
                        "false_positive": (
                            metrics["confusion_matrix"][
                                "false_positive"
                            ]
                        ),
                        "false_negative": (
                            metrics["confusion_matrix"][
                                "false_negative"
                            ]
                        ),
                        "true_positive": (
                            metrics["confusion_matrix"][
                                "true_positive"
                            ]
                        ),
                    }

                    if metrics["roc_auc"] is not None:
                        mlflow_metrics["roc_auc"] = (
                            metrics["roc_auc"]
                        )

                    if metrics["pr_auc"] is not None:
                        mlflow_metrics["pr_auc"] = (
                            metrics["pr_auc"]
                        )

                    self.mlflow.log_metrics(
                        mlflow_metrics
                    )

                finally:
                    self.mlflow.end_run()
            
            PipelineControl.check_stop(
                "before saving the best model"
            )

            (
                best_model_name,
                best_model,
                best_score,
                best_metric,
            ) = self.select_best_model(
                models=models,
                evaluation_results=evaluation_results,
            )

            self.save_model(
                best_model,
                best_model_name,
                feature_columns=X.columns.tolist(),
            )

            if self.log_mlflow_model:
                try:
                    self.mlflow.log_model(
                        best_model,
                        name="trained_model",
                    )
                except Exception:
                    self.logger.exception(
                        "MLflow model artifact logging failed. "
                        "Training metrics and the local model were already saved."
                    )
            else:
                self.logger.info(
                    "Skipping MLflow model artifact logging for this run."
                )

            self.logger.info(
                "Best model selected: %s (F1 = %.4f)",
                best_model_name,
                best_score,
            )
            
            self.mlflow.log_tags({
                "best_model": best_model_name,
                "dataset": self.dataset_name,
                "feature_set": self.feature_set,
                "label_type": "Rule-based",
            })

        finally:

            self.mlflow.end_run()
        
        best_model_metrics = (
            evaluation_results[best_model_name]["metrics"]
        )

        return {
            "models": models,
            "evaluation_results": evaluation_results,
            "best_model_name": best_model_name,
            "best_model": best_model,
            "best_score": best_score,
            "best_metric": best_metric,
            "best_model_metrics": best_model_metrics,

            # Full prepared dataset used for repeated stratified
            # cross-validation by ExperimentManager.
            #
            # These contain only the configured feature set and target.
            # They are intentionally returned without changing the
            # existing single train/test split evaluation.
            "features": X.copy(),
            "target": y.copy(),
        }
    
    def select_best_model(
        self,
        models: dict,
        evaluation_results: dict,
    ):
        """
        Select the model using the configured primary metric.

        Falls back to F1 when the primary metric is unavailable.
        """

        scored_models = []

        for model_name, report in (
            evaluation_results.items()
        ):
            metrics = report["metrics"]

            score = metrics.get(
                self.primary_metric
            )

            metric_used = (
                self.primary_metric
            )

            if score is None:
                score = metrics.get(
                    "f1",
                    0.0,
                )
                metric_used = "f1"

            scored_models.append(
                (
                    float(score),
                    model_name,
                    metric_used,
                )
            )

        if not scored_models:
            raise ValueError(
                "No model evaluation results were available."
            )

        scored_models.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        best_score, best_model_name, metric_used = (
            scored_models[0]
        )

        self.logger.info(
            "Best model: %s using %s = %.6f",
            best_model_name,
            metric_used,
            best_score,
        )

        return (
            best_model_name,
            models[best_model_name],
            best_score,
            metric_used,
        )