import logging
from pathlib import Path


class Logger:

    _loggers = {}

    @classmethod
    def get_logger(cls, name="emotion_drift"):

        # Return existing logger if already created
        if name in cls._loggers:
            return cls._loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)

        if not logger.handlers:

            project_root = Path(__file__).resolve().parents[2]

            log_dir = project_root / "logs"
            log_dir.mkdir(exist_ok=True)

            log_file = log_dir / "emotion_drift.log"

            formatter = logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )

            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)

            # File handler
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)

            logger.addHandler(console_handler)
            logger.addHandler(file_handler)

        cls._loggers[name] = logger

        return logger