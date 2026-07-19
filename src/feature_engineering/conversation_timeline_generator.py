from typing import Dict, List

import pandas as pd


class ConversationTimelineGenerator:
    """
    Groups conversation dataframe into ordered conversation timelines.
    """

    @staticmethod
    def generate(df: pd.DataFrame) -> Dict[int, List[dict]]:

        timelines = {}

        grouped = df.sort_values(
            ["conversation_id", "turn"]
        ).groupby("conversation_id")

        for conversation_id, group in grouped:

            timeline = []

            for row in group.itertuples(index=False):

                timeline.append(
                    {
                        "turn": row.turn,
                        "speaker": row.speaker,
                        "text": row.text,
                    }
                )

            timelines[conversation_id] = timeline

        return timelines