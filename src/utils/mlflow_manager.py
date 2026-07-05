from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn

from src.utils.config import Config
from src.utils.logger import Logger


class MLflowManager:
    """
    Utility class for managing MLflow experiment tracking.
    """

    def __init__(self) -> None:

        self.logger = Logger.get_logger(__name__)
        self.config = Config()

        tracking_uri = self.config.get(
            "mlflow.tracking_uri",
            "file:./mlruns",
        )

        experiment_name = self.config.get(
            "mlflow.experiment_name",
            "Emotion Drift Prediction",
        )

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    # -----------------------------------------------------
    # Run Management
    # -----------------------------------------------------

    def start_run(
        self,
        run_name: str | None = None,
        nested: bool = False,
    ) -> None:
        """
        Start an MLflow run.
        """

        self.logger.info(
            "Starting MLflow run: %s",
            run_name,
        )

        mlflow.start_run(
            run_name=run_name,
            nested=nested,
        )

    def end_run(self) -> None:
        """
        End the currently active MLflow run.
        """

        if mlflow.active_run():

            self.logger.info("Ending MLflow run.")

            mlflow.end_run()

    # -----------------------------------------------------
    # Logging
    # -----------------------------------------------------

    def log_params(
        self,
        params: dict[str, Any],
    ) -> None:
        """
        Log model or experiment parameters.
        """

        if params:
            mlflow.log_params(params)

    def log_metrics(
        self,
        metrics: dict[str, Any],
    ) -> None:
        """
        Log numeric metrics.
        """

        for key, value in metrics.items():

            if key == "confusion_matrix":
                continue

            if isinstance(value, (int, float)):
                mlflow.log_metric(key, float(value))

    def log_tags(
        self,
        tags: dict[str, str],
    ) -> None:
        """
        Log experiment tags.
        """

        if tags:
            mlflow.set_tags(tags)

    # -----------------------------------------------------
    # Artifacts
    # -----------------------------------------------------

    def log_artifact(
        self,
        artifact_path: str | Path,
    ) -> None:
        """
        Log a single artifact.
        """

        mlflow.log_artifact(str(artifact_path))

    def log_artifacts(
        self,
        directory: str | Path,
    ) -> None:
        """
        Log an entire directory.
        """

        mlflow.log_artifacts(str(directory))

    # -----------------------------------------------------
    # Models
    # -----------------------------------------------------

    def log_model(
        self,
        model: Any,
        name: str = "trained_model",
    ) -> None:
        """
        Log a trained scikit-learn model.
        """

        mlflow.sklearn.log_model(
            sk_model=model,
            name=name,
        )