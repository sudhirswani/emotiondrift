import re
from typing import Set

import pandas as pd
from src.utils.pipeline_control import PipelineControl
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger
from src.feature_engineering.emotion_drift_calculator import (
    EmotionDriftCalculator,
)
logger = Logger.get_logger(__name__)


class ConversationFeatureEngineer:
    """
    Generates one feature row per conversation from turn-level
    emotion predictions and drift scores.
    """

    def __init__(self):
        self.data_manager = DataManager()
        self.coping_words = self._load_dictionary(
            Config.get("paths.mindfulness_dictionary")
        )
        self.distress_words = self._load_dictionary(
            Config.get("paths.distress_dictionary")
        )

    def _load_dictionary(self, path) -> Set[str]:
        logger.info("Loading dictionary: %s", path)
        df = self.data_manager.load_csv(path)
        return set(
            df["word"]
            .astype(str)
            .str.lower()
            .tolist()
        )

    def _analyze_lexical_markers(self, texts):
        coping_count = 0
        distress_count = 0

        for text in texts:
            words = set(
                re.findall(
                    r"\b\w+\b",
                    str(text).lower(),
                )
            )
            coping_count += len(words.intersection(self.coping_words))
            distress_count += len(words.intersection(self.distress_words))

        return coping_count, distress_count

    def _speaker_mean(self, group, speaker: str, column: str) -> float:
        speaker_rows = group[group["speaker"].str.lower() == speaker]
        if speaker_rows.empty:
            return 0.0
        return float(speaker_rows[column].mean())

    def generate(self, drift_df: pd.DataFrame) -> pd.DataFrame:
        required_columns = {
            "conversation_id",
            "turn",
            "speaker",
            "text",
            "dataset",
            "split",
            "dominant_emotion",
            "emotion_drift",
            "emotion_changed",
            "intensity_score",
        }

        missing = required_columns - set(drift_df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        
        emotion_columns = self._detect_emotion_columns(
            drift_df
        )

        logger.info(
            "Using %d emotion probability columns for final-turn "
            "static features.",
            len(emotion_columns),
        )

        logger.info("Generating conversation-level features...")

        rows = []

        ordered_df = drift_df.sort_values(
            ["conversation_id", "turn"]
        )

        grouped = ordered_df.groupby(
            "conversation_id",
            sort=False,
        )

        total_conversations = ordered_df[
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
                "conversation feature engineering before "
                f"conversation {conversation_number}/"
                f"{total_conversations}: "
                f"{conversation_id}"
            )

            texts = (
                group["text"]
                .astype(str)
                .tolist()
            )

            coping_count, distress_count = (
                self._analyze_lexical_markers(
                    texts
                )
            )

            drift_values = group[
                "emotion_drift"
            ].astype(float)

            intensity_values = group[
                "intensity_score"
            ].astype(float)

            # The dataframe now contains customer turns only.
            # Therefore, the final ordered row is the final customer
            # utterance in the conversation.
            final_turn = group.iloc[-1]

            feature_row = {
                "conversation_id": conversation_id,
                "dataset": group["dataset"].iloc[0],
                "split": group["split"].iloc[0],
                "turn_count": int(len(group)),
                "customer_turn_count": int(
                    (
                        group["speaker"]
                        .str.lower() == "customer"
                    ).sum()
                ),
                "agent_turn_count": int(
                    (
                        group["speaker"]
                        .str.lower() == "agent"
                    ).sum()
                ),
                "drift_score": float(
                    drift_values.mean()
                ),
                "max_drift": float(
                    drift_values.max()
                ),
                "drift_variance": float(
                    drift_values.var(ddof=0)
                ),
                "emotion_change_rate": float(
                    group["emotion_changed"].mean()
                ),
                "flow_variability": float(
                    intensity_values
                    .diff()
                    .abs()
                    .fillna(0)
                    .mean()
                ),
                "mean_intensity": float(
                    intensity_values.mean()
                ),
                "max_intensity": float(
                    intensity_values.max()
                ),
                "intensity_variance": float(
                    intensity_values.var(ddof=0)
                ),
                "customer_mean_drift": self._speaker_mean(
                    group,
                    "customer",
                    "emotion_drift",
                ),
                "agent_mean_drift": self._speaker_mean(
                    group,
                    "agent",
                    "emotion_drift",
                ),
                "coping_count": coping_count,
                "distress_count": distress_count,
            }

            feature_row["final_intensity_score"] = float(
                final_turn["intensity_score"]
            )

            for emotion in emotion_columns:
                feature_row[
                    f"final_emotion_{emotion}"
                ] = float(
                    final_turn[emotion]
                )

            rows.append(feature_row)

        feature_df = pd.DataFrame(rows)

        logger.info(
            "Generated features for %d conversations.",
            len(feature_df),
        )

        return feature_df
    
    @staticmethod
    def _detect_emotion_columns(
        df: pd.DataFrame,
    ) -> list[str]:
        """
        Detect the numeric emotion-probability columns produced by
        EmotionPredictionTransformer.
        """

        numeric_columns = (
            df.select_dtypes(include="number")
            .columns
            .tolist()
        )

        emotion_columns = [
            column
            for column in numeric_columns
            if column
            not in EmotionDriftCalculator.NON_EMOTION_COLUMNS
        ]

        if not emotion_columns:
            raise ValueError(
                "No emotion probability columns were found in the "
                "conversation drift dataframe."
            )

        return emotion_columns
