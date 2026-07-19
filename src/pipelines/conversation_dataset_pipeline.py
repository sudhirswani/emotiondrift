from src.datasets.dataset_factory import DatasetFactory
from src.preprocessing.data_manager import DataManager
from src.profiling.dataset_profiler import DatasetProfiler
from src.utils.config import Config
from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class ConversationDatasetPipeline:
    """
    Loads a raw conversation dataset and saves the unified turn-level dataframe.
    """

    def __init__(self):
        self.config = Config.load()
        self.data_manager = DataManager()

        conversation_cfg = self.config.get("conversation", {})
        self.dataset_name = conversation_cfg.get("dataset", "abcd")
        self.dataset_path = self.config["paths"]["conversation_dataset_path"]
        self.output_path = self.config["paths"]["conversation_turns"]

    def run(self):
        logger.info("=" * 60)
        logger.info("Conversation Dataset Pipeline Started")
        logger.info("=" * 60)

        taskmaster_versions = Config.get(
            "taskmaster.versions",
            None,
        )

        loader = DatasetFactory.create(
            name=self.dataset_name,
            dataset_path=self.dataset_path,
            taskmaster_versions=taskmaster_versions,
        )

        df = loader.load()

        #df = df[df["speaker"].str.lower() == "customer"].reset_index(drop=True)
        #df = df.head(1000)

        stats = DatasetProfiler.profile(df)
        logger.info("Conversation dataset profile: %s", stats)

        self.data_manager.save_parquet(
            df,
            self.output_path,
        )

        logger.info("Conversation Dataset Pipeline Finished")

        return df
