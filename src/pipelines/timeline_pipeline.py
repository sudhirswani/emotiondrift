"""
Timeline Generation Pipeline

Pipeline:

emotion_vectors.parquet
        ↓
Load emotion vectors
        ↓
Generate timelines
        ↓
Save timelines.parquet
"""

from src.feature_engineering.timeline_generator import TimelineGenerator
from src.preprocessing.data_manager import DataManager
from src.utils.logger import Logger
from src.utils.config import Config


logger = Logger.get_logger(__name__)


class TimelinePipeline:

    def __init__(self):

        self.data_manager = DataManager()

        self.timeline_generator = TimelineGenerator(
            sequence_length=Config.get("timeline.sequence_length")
        )

        self.input_path = Config.get("paths.emotion_vectors")
        self.output_path = Config.get("paths.timelines")
        
    def load_data(self):
        """
        Load emotion vectors.
        """
        logger.info(
            "Loading emotion vectors from %s",
            self.input_path,
        )

        return self.data_manager.load_parquet(self.input_path)

    def generate_timelines(self, emotion_df):
        """
        Generate timelines.
        """
        logger.info("Generating timelines...")

        return self.timeline_generator.generate(emotion_df)

    def save_data(self, timeline_df):
        """
        Save generated timelines.
        """
        logger.info(
            "Saving timelines to %s",
            self.output_path,
        )

        self.data_manager.save_parquet(
            timeline_df,
            self.output_path,
        )

    def run(self):
        """
        Execute the complete timeline generation pipeline.
        """
        logger.info(
            "=" * 60
        )
        logger.info(
            "Starting Timeline Generation Pipeline"
        )
        logger.info(
            "=" * 60
        )

        emotion_df = self.load_data()

        timeline_df = self.generate_timelines(
            emotion_df
        )

        self.save_data(
            timeline_df
        )

        logger.info(
            "=" * 60
        )

        logger.info(
            "Timeline Generation Pipeline completed successfully."
        )

        logger.info(
            "=" * 60
        )

        return timeline_df