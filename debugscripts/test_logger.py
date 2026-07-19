from src.utils.logger import Logger

logger = Logger.get_logger()

logger.info("Starting project...")

logger.info("Loading GoEmotions dataset")

logger.warning("Missing values detected")

logger.error("This is a test error")

logger.info("Finished")