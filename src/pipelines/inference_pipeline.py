from src.inference.predictor import Predictor
from src.pipelines.emotion_extraction_pipeline import (
    EmotionExtractionPipeline,
)
from src.pipelines.timeline_pipeline import TimelinePipeline
from src.pipelines.feature_engineering_pipeline import (
    FeatureEngineeringPipeline,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class InferencePipeline:
    """
    Execute the complete inference workflow.
    """

    def __init__(self) -> None:

        self.emotion_pipeline = EmotionExtractionPipeline()
        self.timeline_pipeline = TimelinePipeline()
        self.feature_pipeline = FeatureEngineeringPipeline()
        self.predictor = Predictor()

    def run(self) -> None:
        """
        Execute the complete inference pipeline.
        """

        logger.info("=" * 60)
        logger.info("Inference Pipeline Started")
        logger.info("=" * 60)

        self.emotion_pipeline.run()

        self.timeline_pipeline.run()

        self.feature_pipeline.run()

        self.predictor.run()

        logger.info("=" * 60)
        logger.info("Inference Pipeline Finished")
        logger.info("=" * 60)