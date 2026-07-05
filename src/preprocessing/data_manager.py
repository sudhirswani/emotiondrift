from pathlib import Path
import pickle

import pandas as pd

from src.utils.logger import Logger

logger = Logger.get_logger(__name__)


class DataManager:
    """
    Handles reading and writing datasets and models.
    """

    @staticmethod
    def load_csv(path: Path) -> pd.DataFrame:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")

        logger.info(f"Loading CSV: {path}")

        return pd.read_csv(path)

    @staticmethod
    def load_parquet(path: Path) -> pd.DataFrame:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")

        logger.info(f"Loading Parquet: {path}")

        return pd.read_parquet(path)

    @staticmethod
    def save_parquet(df: pd.DataFrame, path: Path):

        path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving Parquet: {path}")

        df.to_parquet(path, index=False)

    @staticmethod
    def save_pickle(obj, path: Path):

        path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving Pickle: {path}")

        with open(path, "wb") as f:
            pickle.dump(obj, f)

    @staticmethod
    def load_pickle(path: Path):

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")

        logger.info(f"Loading Pickle: {path}")

        with open(path, "rb") as f:
            return pickle.load(f)