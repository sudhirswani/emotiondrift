from src.training.trainer import Trainer
from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class ConversationTrainingPipeline:
    """
    Train classifiers using a conversation-level training dataset.
    """

    def __init__(self):
        training_dataset_path = Config.get(
            "paths.conversation_training_dataset"
        )

        dataset_name = Config.get(
            "conversation.dataset",
            "conversation",
        )

        if dataset_name.lower() == "taskmaster":
            versions = Config.get(
                "taskmaster.versions",
                [],
            )

            normalized_versions = [
                str(version).upper()
                for version in versions
            ]

            if normalized_versions:
                dataset_name = (
                    "taskmaster_"
                    + "_".join(
                        normalized_versions
                    )
                )

        self.trainer = Trainer(
            dataset_path=training_dataset_path,
            dataset_name=dataset_name,
        )

    def run(self):
        logger.info("=" * 60)
        logger.info(
            "Conversation Training Pipeline Started"
        )
        logger.info("=" * 60)

        result = self.trainer.train()

        logger.info(
            "Conversation Training Pipeline Finished"
        )

        return result