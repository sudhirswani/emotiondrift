"""
Label Generation Pipeline

Pipeline

timeline_features.parquet
        ↓
Load engineered features
        ↓
Generate synthetic labels
        ↓
Save training_dataset.parquet
"""

from src.labeling.label_generator import LabelGenerator
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class LabelPipeline:
    """
    Pipeline for generating synthetic labels from engineered features.
    """

    def __init__(self):
        """
        Initialize the label generation pipeline.
        """

        self.data_manager = DataManager()

        self.label_generator = LabelGenerator()

        self.input_path = Config.get("paths.timeline_features")
        self.output_path = Config.get("paths.training_dataset")

    def load_data(self):
        """
        Load engineered features.
        """

        logger.info(
            "Loading engineered features from %s",
            self.input_path,
        )

        return self.data_manager.load_parquet(
            self.input_path
        )

    def generate_labels(self, feature_df):
        """
        Generate synthetic labels.
        """

        logger.info(
            "Generating intervention labels..."
        )

        return self.label_generator.generate(
            feature_df
        )

    def save_data(self, labeled_df):
        """
        Save labeled dataset.
        """

        logger.info(
            "Saving training dataset to %s",
            self.output_path,
        )

        self.data_manager.save_parquet(
            labeled_df,
            self.output_path,
        )

    def run(self):
        """
        Execute the complete Label Generation Pipeline.
        """

        logger.info("=" * 60)
        logger.info(
            "Starting Label Generation Pipeline"
        )
        logger.info("=" * 60)

        feature_df = self.load_data()

        labeled_df = self.generate_labels(
            feature_df
        )

        self.save_data(
            labeled_df
        )

        logger.info("=" * 60)
        logger.info(
            "Label Generation Pipeline Finished"
        )
        logger.info("=" * 60)

        return labeled_df