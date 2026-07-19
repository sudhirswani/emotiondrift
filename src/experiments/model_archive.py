from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ExperimentModelArchive:
    """
    Save trained experiment models and their metadata.

    Models are stored separately from the normal inference model:

        models/experiments/<dataset>/<feature_set>_<model>.joblib
    """

    def __init__(
        self,
        output_directory: str | Path | None = None,
    ) -> None:
        configured_directory = (
            output_directory
            if output_directory is not None
            else Config.get(
                "experiments.model_directory",
                "models/experiments",
            )
        )

        self.output_directory = Path(
            configured_directory
        )

    @staticmethod
    def _safe_name(
        value: str,
    ) -> str:
        """
        Convert a display value to a stable filename-safe name.
        """

        normalized = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            value.strip().lower(),
        )

        return normalized.strip("_")

    def _dataset_directory(
        self,
        dataset_key: str,
    ) -> Path:
        """
        Return and create the model directory for one dataset.
        """

        directory = (
            self.output_directory
            / self._safe_name(dataset_key)
        )

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        return directory

    def _base_path(
        self,
        dataset_key: str,
        feature_set: str,
        model_name: str,
    ) -> Path:
        """
        Build the common path used by model and metadata files.
        """

        dataset_directory = self._dataset_directory(
            dataset_key
        )

        filename = "_".join(
            [
                self._safe_name(feature_set),
                self._safe_name(model_name),
            ]
        )

        return dataset_directory / filename

    @staticmethod
    def _serializable_metadata(
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Convert common non-JSON scalar values into serializable
        Python values.
        """

        serializable: dict[str, Any] = {}

        for key, value in metadata.items():
            if hasattr(value, "item"):
                value = value.item()

            if isinstance(
                value,
                Path,
            ):
                value = str(value)

            serializable[key] = value

        return serializable

    def save(
        self,
        model: Any,
        dataset_key: str,
        dataset_name: str,
        feature_set: str,
        model_name: str,
        feature_columns: list[str],
        training_samples: int,
        positive_samples: int,
        negative_samples: int,
        metrics: dict[str, Any] | None = None,
        overwrite: bool = True,
    ) -> tuple[Path, Path]:
        """
        Save one experiment model and its metadata JSON.

        Returns:
            model_path
            metadata_path
        """

        if model is None:
            raise ValueError(
                "Cannot archive a missing model."
            )

        if not feature_columns:
            raise ValueError(
                "Cannot archive a model without feature columns."
            )

        if training_samples <= 0:
            raise ValueError(
                "training_samples must be greater than zero."
            )

        if positive_samples < 0 or negative_samples < 0:
            raise ValueError(
                "Class counts cannot be negative."
            )

        if (
            positive_samples
            + negative_samples
            != training_samples
        ):
            raise ValueError(
                "positive_samples + negative_samples must equal "
                "training_samples."
            )

        base_path = self._base_path(
            dataset_key=dataset_key,
            feature_set=feature_set,
            model_name=model_name,
        )

        model_path = base_path.with_suffix(
            ".joblib"
        )

        metadata_path = base_path.with_suffix(
            ".json"
        )

        if not overwrite:
            existing_files = [
                path
                for path in [
                    model_path,
                    metadata_path,
                ]
                if path.exists()
            ]

            if existing_files:
                raise FileExistsError(
                    "Experiment model archive already exists: "
                    f"{existing_files}"
                )

        joblib.dump(
            model,
            model_path,
        )

        metadata = {
            "dataset_key": dataset_key,
            "dataset_name": dataset_name,
            "feature_set": feature_set,
            "model_name": model_name,
            "feature_columns": list(
                feature_columns
            ),
            "feature_count": len(
                feature_columns
            ),
            "training_samples": int(
                training_samples
            ),
            "positive_samples": int(
                positive_samples
            ),
            "negative_samples": int(
                negative_samples
            ),
            "positive_rate": float(
                positive_samples
                / training_samples
            ),
            "created_at": (
                datetime.now().isoformat()
            ),
            "model_file": model_path.name,
        }

        if metrics:
            metadata["metrics"] = (
                self._serializable_metadata(
                    metrics
                )
            )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        logger.info(
            "Archived experiment model to: %s",
            model_path,
        )

        logger.info(
            "Archived experiment metadata to: %s",
            metadata_path,
        )

        return model_path, metadata_path

    def load_model(
        self,
        dataset_key: str,
        feature_set: str,
        model_name: str,
    ) -> Any:
        """
        Load a previously archived experiment model.
        """

        model_path = self._base_path(
            dataset_key=dataset_key,
            feature_set=feature_set,
            model_name=model_name,
        ).with_suffix(
            ".joblib"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                "Archived experiment model was not found: "
                f"{model_path}"
            )

        return joblib.load(
            model_path
        )

    def load_metadata(
        self,
        dataset_key: str,
        feature_set: str,
        model_name: str,
    ) -> dict[str, Any]:
        """
        Load metadata for a previously archived model.
        """

        metadata_path = self._base_path(
            dataset_key=dataset_key,
            feature_set=feature_set,
            model_name=model_name,
        ).with_suffix(
            ".json"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                "Archived experiment metadata was not found: "
                f"{metadata_path}"
            )

        return json.loads(
            metadata_path.read_text(
                encoding="utf-8",
            )
        )