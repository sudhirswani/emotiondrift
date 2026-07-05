"""
Timeline Generator

Creates fixed-length emotion timelines from the emotion vectors produced by
the Emotion Extraction Pipeline.

Current implementation:
- Uses non-overlapping chunks (same behaviour as the original prototype).
- Maps dominant GoEmotions labels to psychological intensity scores (1-5).

Future versions can extend this class to generate user-based timelines from
Reddit data without changing the public interface.
"""

from typing import Dict, List

import pandas as pd

from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class TimelineGenerator:
    """
    Generates fixed-length timelines from emotion prediction data.
    """

    EMOTION_TO_INTENSITY: Dict[str, int] = {
        "admiration": 1,
        "amusement": 1,
        "anger": 4,
        "annoyance": 3,
        "approval": 1,
        "caring": 1,
        "confusion": 3,
        "curiosity": 2,
        "desire": 1,
        "disappointment": 3,
        "disapproval": 3,
        "disgust": 4,
        "embarrassment": 3,
        "excitement": 1,
        "fear": 4,
        "gratitude": 1,
        "grief": 5,
        "joy": 1,
        "love": 1,
        "nervousness": 4,
        "optimism": 1,
        "pride": 1,
        "realization": 2,
        "relief": 1,
        "remorse": 5,
        "sadness": 5,
        "surprise": 2,
        "neutral": 2,
    }

    def __init__(self, sequence_length: int = 10):
        """
        Parameters
        ----------
        sequence_length : int
            Number of posts per timeline.
        """
        self.sequence_length = sequence_length

    def _validate_dataframe(self, df: pd.DataFrame) -> None:
        """
        Validate that the required columns exist.
        """

        required_columns = {
            "clean_text",
            "dominant_emotion",
        }

        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {sorted(missing)}"
            )

    def _map_to_intensity_scores(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Convert dominant emotions into psychological intensity scores.
        """

        logger.info("Mapping dominant emotions to intensity scores...")

        df = df.copy()

        df["intensity_score"] = (
            df["dominant_emotion"]
            .map(self.EMOTION_TO_INTENSITY)
        )

        if df["intensity_score"].isna().any():
            unknown = (
                df.loc[df["intensity_score"].isna(), "dominant_emotion"]
                .unique()
                .tolist()
            )

            raise ValueError(
                f"Unknown emotion labels found: {unknown}"
            )

        return df

    def _create_timelines(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Create fixed-length non-overlapping timelines.

        Any incomplete final chunk is discarded.
        """

        logger.info(
            "Creating timelines with sequence length %d...",
            self.sequence_length,
        )

        timelines = []

        total_rows = len(df)

        discarded = total_rows % self.sequence_length

        for start in range(0, total_rows, self.sequence_length):

            chunk = df.iloc[start:start + self.sequence_length]

            if len(chunk) != self.sequence_length:
                continue

            timelines.append(
                {
                    "timeline_id": len(timelines),

                    "clean_text_sequence": chunk["clean_text"].tolist(),

                    "dominant_emotion_sequence":
                        chunk["dominant_emotion"].tolist(),

                    "intensity_sequence":
                        chunk["intensity_score"].tolist(),
                }
            )

        logger.info(
            "Generated %d timelines.",
            len(timelines),
        )

        if discarded:
            logger.info(
                "Discarded %d remaining records "
                "that could not form a complete timeline.",
                discarded,
            )

        return pd.DataFrame(timelines)

    def generate(
        self,
        emotion_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate emotion timelines.

        Parameters
        ----------
        emotion_df : pd.DataFrame
            Output from EmotionExtractionPipeline.

        Returns
        -------
        pd.DataFrame
            Timeline dataframe.
        """

        logger.info("Starting timeline generation...")

        self._validate_dataframe(emotion_df)

        emotion_df = self._map_to_intensity_scores(emotion_df)

        timeline_df = self._create_timelines(emotion_df)

        logger.info(
            "Timeline generation completed successfully."
        )

        return timeline_df