import pandas as pd


class DatasetProfiler:

    @staticmethod
    def profile(df: pd.DataFrame):

        stats = {}

        stats["total_rows"] = len(df)

        stats["total_conversations"] = (
            df["conversation_id"].nunique()
        )

        stats["total_speakers"] = (
            df["speaker"].nunique()
        )

        stats["speaker_distribution"] = (
            df["speaker"]
            .value_counts()
            .to_dict()
        )

        stats["split_distribution"] = (
            df["split"]
            .value_counts()
            .to_dict()
        )

        turns = (
            df.groupby("conversation_id")
              .size()
        )

        stats["avg_turns"] = round(
            turns.mean(),
            2
        )

        stats["median_turns"] = round(
            turns.median(),
            2
        )

        stats["max_turns"] = int(
            turns.max()
        )

        stats["min_turns"] = int(
            turns.min()
        )

        return stats