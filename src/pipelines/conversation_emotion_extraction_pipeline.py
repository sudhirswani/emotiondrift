import pandas as pd

from src.feature_engineering.emotion_prediction_transformer import (
    EmotionPredictionTransformer,
)
from src.preprocessing.data_manager import DataManager
from src.preprocessing.text_cleaner import TextCleaner
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ConversationEmotionExtractionPipeline:
    """
    Clean conversation utterances and extract emotion probabilities
    from customer turns only.

    Complete conversations remain available in the original
    conversation-turns file for debugging and reporting.
    """

    def __init__(self):
        self.config = Config.load()
        self.data_manager = DataManager()

        self.input_path = self.config[
            "paths"
        ]["conversation_turns"]

        self.output_path = self.config[
            "paths"
        ]["conversation_emotion_vectors"]

    def clean_data(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Clean the text of every conversation turn.
        """

        if "text" not in df.columns:
            raise ValueError(
                "Conversation dataframe must contain a 'text' column."
            )

        df = df.copy()

        df["clean_text"] = (
            df["text"]
            .astype(str)
            .apply(TextCleaner.clean)
        )

        return df

    def select_customer_turns(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Return customer utterances while preserving conversation
        identifiers and original turn numbers.
        """

        if "speaker" not in df.columns:
            raise ValueError(
                "Conversation dataframe must contain a 'speaker' column."
            )

        customer_df = df[
            df["speaker"]
            .astype(str)
            .str.lower()
            .eq("customer")
        ].copy()

        if customer_df.empty:
            raise ValueError(
                "No customer utterances were found in the "
                "conversation dataset."
            )

        return customer_df

    def run(self) -> pd.DataFrame:
        """
        Execute customer-only conversation emotion extraction.
        """

        logger.info("=" * 60)
        logger.info(
            "Conversation Emotion Extraction Pipeline Started"
        )
        logger.info("=" * 60)

        conversation_df = self.data_manager.load_parquet(
            self.input_path
        )

        cleaned_df = self.clean_data(
            conversation_df
        )

        customer_df = self.select_customer_turns(
            cleaned_df
        )

        logger.info(
            "Extracting emotions from %d customer utterances "
            "out of %d total conversation turns.",
            len(customer_df),
            len(conversation_df),
        )

        transformer = EmotionPredictionTransformer(
            text_column="clean_text"
        )

        emotion_df = transformer.transform(
            customer_df
        )

        self.data_manager.save_parquet(
            emotion_df,
            self.output_path,
        )

        logger.info(
            "Saved %d customer emotion rows to %s.",
            len(emotion_df),
            self.output_path,
        )

        logger.info(
            "Conversation Emotion Extraction Pipeline Finished"
        )

        return emotion_df