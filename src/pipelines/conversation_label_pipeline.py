from src.labeling.label_generator import LabelGenerator
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class ConversationLabelPipeline:
    """
    Generates synthetic labels for conversation-level features.
    """

    def __init__(self):
        self.config = Config.load()
        self.data_manager = DataManager()
        self.input_path = self.config["paths"]["conversation_features"]
        self.output_path = self.config["paths"]["conversation_training_dataset"]
        self.label_generator = LabelGenerator()

    def run(self):
        logger.info("=" * 60)
        logger.info("Conversation Label Pipeline Started")
        logger.info("=" * 60)

        feature_df = self.data_manager.load_parquet(self.input_path)
        labeled_df = self.label_generator.generate(feature_df)

        self.data_manager.save_parquet(
            labeled_df,
            self.output_path,
        )

        logger.info("Conversation Label Pipeline Finished")

        return labeled_df
