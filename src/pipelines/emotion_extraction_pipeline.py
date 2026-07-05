"""
Emotion Extraction Pipeline

This pipeline performs the following steps:

1. Load raw dataset
2. Clean text
3. Extract GoEmotions probabilities
4. Save emotion dataset as Parquet
"""

from pathlib import Path

import pandas as pd

from src.utils.config import Config
from src.utils.logger import Logger

from src.preprocessing.data_manager import DataManager
from src.preprocessing.text_cleaner import TextCleaner
from src.feature_engineering.emotion_extractor import EmotionExtractor


logger = Logger.get_logger(__name__)


class EmotionExtractionPipeline:
    """
    Pipeline to generate emotion probability vectors from raw text.
    """

    def __init__(self):

        self.config = Config.load()

        self.extractor = EmotionExtractor()

    # ----------------------------------------------------------
    # Load
    # ----------------------------------------------------------

    def load_data(self) -> pd.DataFrame:

        path = self.config["paths"]["raw_data"]

        logger.info(f"Loading dataset: {path}")

        df = DataManager.load_csv(path)

        #df = df.head(1000)

        logger.info(f"Loaded {len(df):,} rows")

        return df

    # ----------------------------------------------------------
    # Clean
    # ----------------------------------------------------------

    def clean_data(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        logger.info("Cleaning text...")

        df = df.copy()

        if "text" not in df.columns:
            raise ValueError("Dataset must contain 'text' column.")

        df["clean_text"] = df["text"].apply(
            TextCleaner.clean
        )

        logger.info("Text cleaning completed.")

        return df

    # ----------------------------------------------------------
    # Emotion Extraction
    # ----------------------------------------------------------

    def extract_emotions(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:

        logger.info("Extracting emotions...")

        predictions = self.extractor.predict_batch(
            df["clean_text"].tolist()
        )

        rows = []

        for prediction in predictions:

            row = prediction.probabilities.copy()

            row["dominant_emotion"] = prediction.dominant_emotion

            rows.append(row)

        emotion_df = pd.DataFrame(rows)

        df = pd.concat(
            [
                df.reset_index(drop=True),
                emotion_df.reset_index(drop=True)
            ],
            axis=1
        )

        logger.info("Emotion extraction completed.")

        return df

    # ----------------------------------------------------------
    # Save
    # ----------------------------------------------------------

    def save_data(
        self,
        df: pd.DataFrame
    ) -> None:

        path = self.config["paths"]["emotion_vectors"]

        logger.info(f"Saving emotion dataset: {path}")

        DataManager.save_parquet(
            df,
            path
        )

        logger.info("Dataset saved successfully.")

    # ----------------------------------------------------------
    # Run
    # ----------------------------------------------------------

    def run(self):

        logger.info("=" * 60)
        logger.info("Emotion Extraction Pipeline Started")
        logger.info("=" * 60)

        df = self.load_data()

        df = self.clean_data(df)

        df = self.extract_emotions(df)

        self.save_data(df)

        logger.info("=" * 60)
        logger.info("Emotion Extraction Pipeline Finished")
        logger.info("=" * 60)