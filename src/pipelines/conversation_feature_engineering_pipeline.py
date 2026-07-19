from src.feature_engineering.conversation_feature_engineer import (
    ConversationFeatureEngineer,
)
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class ConversationFeatureEngineeringPipeline:
    """
    Converts turn-level conversation drift data into one feature row per conversation.
    """

    def __init__(self):
        self.config = Config.load()
        self.data_manager = DataManager()
        self.input_path = self.config["paths"]["conversation_drift"]
        self.output_path = self.config["paths"]["conversation_features"]
        self.feature_engineer = ConversationFeatureEngineer()

    def run(self):
        logger.info("=" * 60)
        logger.info("Conversation Feature Engineering Pipeline Started")
        logger.info("=" * 60)

        drift_df = self.data_manager.load_parquet(self.input_path)
        feature_df = self.feature_engineer.generate(drift_df)

        self.data_manager.save_parquet(
            feature_df,
            self.output_path,
        )

        logger.info("Conversation Feature Engineering Pipeline Finished")

        return feature_df
