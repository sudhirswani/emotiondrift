"""
Feature Engineer

Generates machine learning features from emotion timelines.

Features generated:
- step_1 ... step_n
- drift_score
- flow_variability
- coping_count
- distress_count
"""

import re
from typing import Set

import pandas as pd

from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class FeatureEngineer:
    """
    Generates machine learning features from timelines.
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
        """
        Load a psychological dictionary.
        """

        logger.info("Loading dictionary: %s", path)

        df = self.data_manager.load_csv(path)

        return set(
            df["word"]
            .astype(str)
            .str.lower()
            .tolist()
        )

    def _analyze_lexical_markers(
        self,
        texts,
    ):
        """
        Count coping and distress markers.
        """

        coping_count = 0
        distress_count = 0

        for text in texts:

            words = set(
                re.findall(
                    r"\b\w+\b",
                    str(text).lower(),
                )
            )

            coping_count += len(
                words.intersection(self.coping_words)
            )

            distress_count += len(
                words.intersection(self.distress_words)
            )

        return coping_count, distress_count

    def _calculate_drift_score(
        self,
        sequence,
    ):

        total_transitions = len(sequence) - 1

        emotion_changes = 0

        for i in range(total_transitions):

            if sequence[i] != sequence[i + 1]:
                emotion_changes += 1

        return emotion_changes / total_transitions

    def _calculate_flow_variability(
        self,
        sequence,
    ):

        total_transitions = len(sequence) - 1

        total_distance = 0

        for i in range(total_transitions):

            total_distance += abs(
                sequence[i + 1] - sequence[i]
            )

        return total_distance / total_transitions

    def generate(
        self,
        timeline_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate machine learning features.
        """

        logger.info("Generating timeline features...")

        rows = []

        sequence_length = Config.get(
            "timeline.sequence_length"
        )

        for _, row in timeline_df.iterrows():

            sequence = row["intensity_sequence"]

            texts = row["clean_text_sequence"]

            drift_score = self._calculate_drift_score(
                sequence
            )

            flow_variability = (
                self._calculate_flow_variability(
                    sequence
                )
            )

            coping_count, distress_count = (
                self._analyze_lexical_markers(
                    texts
                )
            )

            feature_row = {
                "timeline_id": row["timeline_id"],
                "drift_score": drift_score,
                "flow_variability": flow_variability,
                "coping_count": coping_count,
                "distress_count": distress_count,
            }

            for i in range(sequence_length):

                feature_row[f"step_{i+1}"] = sequence[i]

            rows.append(feature_row)

        feature_df = pd.DataFrame(rows)

        ordered_columns = [
            "timeline_id",
            *[f"step_{i}" for i in range(1, sequence_length + 1)],
            "drift_score",
            "flow_variability",
            "coping_count",
            "distress_count",
        ]
        feature_df = feature_df[ordered_columns]

        logger.info(
            "Generated features for %d timelines.",
            len(feature_df),
        )

        return feature_df