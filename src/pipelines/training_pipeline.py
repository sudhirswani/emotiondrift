from src.training.trainer import Trainer
from src.utils.logger import Logger


class TrainingPipeline:
    """
    Pipeline responsible for training and selecting the best
    Emotion Drift Prediction model.
    """

    def __init__(self):

        self.logger = Logger.get_logger(__name__)
        self.trainer = Trainer(
            dataset_name="goemotions",
        )

    def run(self):
        """
        Execute the model training pipeline.
        """

        self.logger.info("=" * 60)
        self.logger.info("Starting Training Pipeline")
        self.logger.info("=" * 60)

        training_results = self.trainer.train()

        self.logger.info(
            "Training Pipeline completed successfully."
        )

        return training_results