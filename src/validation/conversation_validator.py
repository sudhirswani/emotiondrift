import pandas as pd


class ConversationValidator:
    """
    Validates the unified conversation dataframe produced by
    dataset loaders.
    """

    REQUIRED_COLUMNS = [
        "conversation_id",
        "turn",
        "speaker",
        "text",
        "dataset",
        "split",
    ]

    VALID_SPEAKERS = {
        "agent",
        "customer",
        "user",
        "system",
        "assistant",
    }

    @classmethod
    def validate(cls, df: pd.DataFrame) -> None:

        cls._validate_columns(df)
        cls._validate_nulls(df)
        cls._validate_turns(df)
        cls._validate_speakers(df)

    @classmethod
    def _validate_columns(cls, df):

        missing = set(cls.REQUIRED_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

    @classmethod
    def _validate_nulls(cls, df):

        if df["conversation_id"].isnull().any():
            raise ValueError("conversation_id contains null values.")

        if df["text"].isnull().any():
            raise ValueError("text contains null values.")

    @classmethod
    def _validate_turns(cls, df):

        if (df["turn"] < 0).any():
            raise ValueError("Turn number cannot be negative.")

    @classmethod
    def _validate_speakers(cls, df):

        invalid = (
            set(df["speaker"].str.lower().unique())
            - cls.VALID_SPEAKERS
        )

        if invalid:
            raise ValueError(
                f"Unknown speaker(s): {invalid}"
            )