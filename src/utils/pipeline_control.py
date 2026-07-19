from pathlib import Path

from src.utils.config import Config
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


class PipelineStopRequested(RuntimeError):
    """Raised when the user requests a graceful pipeline stop."""


class PipelineControl:
    """
    Centralized control for stopping long-running pipelines.

    Create the configured flag file to request a graceful stop.
    """

    DEFAULT_STOP_FILE = "stop.flag"

    @classmethod
    def get_stop_file(cls) -> Path:
        configured_path = Config.get(
            "pipeline_control.stop_file",
            cls.DEFAULT_STOP_FILE,
        )

        return Path(configured_path)

    @classmethod
    def stop_requested(cls) -> bool:
        return cls.get_stop_file().exists()

    @classmethod
    def check_stop(cls, location: str = "") -> None:
        """
        Raise PipelineStopRequested when the stop flag exists.
        """

        if not cls.stop_requested():
            return

        stop_file = cls.get_stop_file()

        message = "Graceful stop requested"

        if location:
            message += f" at: {location}"

        message += f". Stop file: {stop_file}"

        logger.warning(message)

        raise PipelineStopRequested(message)

    @classmethod
    def clear_stop_file(cls) -> bool:
        """
        Remove an existing stop flag.

        Returns True when a file was removed.
        """

        stop_file = cls.get_stop_file()

        if not stop_file.exists():
            return False

        stop_file.unlink()

        logger.info(
            "Removed stop file: %s",
            stop_file,
        )

        return True