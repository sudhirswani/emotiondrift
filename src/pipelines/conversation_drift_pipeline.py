from src.feature_engineering.emotion_drift_calculator import EmotionDriftCalculator
from src.preprocessing.data_manager import DataManager
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class ConversationDriftPipeline:
    """
    Adds turn-level emotion drift metrics to conversation emotion vectors.
    """

    def __init__(self):
        self.config = Config.load()
        self.data_manager = DataManager()
        self.input_path = self.config["paths"]["conversation_emotion_vectors"]
        self.output_path = self.config["paths"]["conversation_drift"]
        self.calculator = EmotionDriftCalculator()

    def run(self):
        logger.info("=" * 60)
        logger.info("Conversation Drift Pipeline Started")
        logger.info("=" * 60)

        emotion_df = self.data_manager.load_parquet(self.input_path)
        drift_df = self.calculator.calculate(emotion_df)

        self.data_manager.save_parquet(
            drift_df,
            self.output_path,
        )

        logger.info("Conversation Drift Pipeline Finished")

        return drift_df
