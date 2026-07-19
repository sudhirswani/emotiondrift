from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from src.feature_engineering.timeline_generator import TimelineGenerator
from src.utils.logger import Logger
from src.utils.pipeline_control import PipelineControl

logger = Logger.get_logger(__name__)


class EmotionDriftCalculator:
    """
    Computes turn-level emotion drift inside each conversation.

    Drift is calculated as Euclidean distance between consecutive
    emotion probability vectors within the same conversation.
    """

    NON_EMOTION_COLUMNS = {
        "conversation_id",
        "turn",
        "speaker",
        "text",
        "clean_text",
        "dataset",
        "split",
        "dominant_emotion",
        "intensity_score",
        "emotion_drift",
        "emotion_changed",
        "raw_turn_index",
    }

    def __init__(self, emotion_columns: Optional[Iterable[str]] = None):
        self.emotion_columns = list(emotion_columns) if emotion_columns else None

    def _detect_emotion_columns(self, df: pd.DataFrame) -> List[str]:
        if self.emotion_columns:
            missing = set(self.emotion_columns) - set(df.columns)
            if missing:
                raise ValueError(f"Missing emotion columns: {sorted(missing)}")
            return self.emotion_columns

        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        emotion_columns = [
            column
            for column in numeric_columns
            if column not in self.NON_EMOTION_COLUMNS
        ]

        if not emotion_columns:
            raise ValueError("No numeric emotion probability columns found.")

        return emotion_columns

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        required_columns = {
            "conversation_id",
            "turn",
            "dominant_emotion",
        }

        missing = required_columns - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        emotion_columns = self._detect_emotion_columns(df)

        logger.info(
            "Calculating emotion drift using %d emotion columns.",
            len(emotion_columns),
        )

        result = df.copy()
        result = result.sort_values(
            ["conversation_id", "turn"]
        ).reset_index(drop=True)

        result["emotion_drift"] = 0.0
        result["emotion_changed"] = False

        grouped = result.groupby(
            "conversation_id",
            sort=False,
        )

        total_conversations = result[
            "conversation_id"
        ].nunique()

        for conversation_number, (
            conversation_id,
            group,
        ) in enumerate(
            grouped,
            start=1,
        ):
            PipelineControl.check_stop(
                "emotion drift calculation before "
                f"conversation {conversation_number}/"
                f"{total_conversations}: "
                f"{conversation_id}"
            )

            indices = group.index.to_list()

            if len(indices) <= 1:
                continue

            vectors = group[
                emotion_columns
            ].to_numpy(
                dtype=float
            )

            previous = vectors[:-1]
            current = vectors[1:]

            distances = np.linalg.norm(
                current - previous,
                axis=1,
            )

            result.loc[
                indices[1:],
                "emotion_drift",
            ] = distances

            dominant = (
                group["dominant_emotion"]
                .astype(str)
                .to_list()
            )

            changed = [
                dominant[i] != dominant[i - 1]
                for i in range(
                    1,
                    len(dominant),
                )
            ]

            result.loc[
                indices[1:],
                "emotion_changed",
            ] = changed

        result["intensity_score"] = (
            result["dominant_emotion"]
            .map(TimelineGenerator.EMOTION_TO_INTENSITY)
        )

        if result["intensity_score"].isna().any():
            unknown = (
                result.loc[
                    result["intensity_score"].isna(),
                    "dominant_emotion",
                ]
                .unique()
                .tolist()
            )
            raise ValueError(f"Unknown emotion labels found: {unknown}")

        logger.info("Emotion drift calculation completed.")

        return result
