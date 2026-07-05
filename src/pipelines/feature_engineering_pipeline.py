"""
Feature Engineering Pipeline

Pipeline

timelines.parquet
        ↓
Load timelines
        ↓
Generate features
        ↓
Save timeline_features.parquet
"""

from src.feature_engineering.feature_engineer import FeatureEngineer
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class FeatureEngineeringPipeline:
    """
    Pipeline for generating machine learning features from emotion timelines.
    """

    def __init__(self):
        """
        Initialize the pipeline.
        """

        self.data_manager = DataManager()

        self.feature_engineer = FeatureEngineer()

        self.input_path = Config.get("paths.timelines")
        self.output_path = Config.get("paths.timeline_features")

    def load_data(self):
        """
        Load timeline data.
        """

        logger.info(
            "Loading timelines from %s",
            self.input_path,
        )

        return self.data_manager.load_parquet(
            self.input_path
        )

    def generate_features(self, timeline_df):
        """
        Generate machine learning features.
        """

        logger.info(
            "Generating timeline features..."
        )

        return self.feature_engineer.generate(
            timeline_df
        )

    def save_data(self, feature_df):
        """
        Save engineered features.
        """

        logger.info(
            "Saving engineered features to %s",
            self.output_path,
        )

        self.data_manager.save_parquet(
            feature_df,
            self.output_path,
        )

    def run(self):
        """
        Execute the complete Feature Engineering Pipeline.
        """

        logger.info("=" * 60)
        logger.info(
            "Starting Feature Engineering Pipeline"
        )
        logger.info("=" * 60)

        timeline_df = self.load_data()

        feature_df = self.generate_features(
            timeline_df
        )

        self.save_data(feature_df)

        logger.info("=" * 60)
        logger.info(
            "Feature Engineering Pipeline Finished"
        )
        logger.info("=" * 60)

        return feature_df