from abc import ABC, abstractmethod
import pandas as pd


class BaseDatasetLoader(ABC):
    """Base class for all dataset loaders."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load dataset and return a unified dataframe."""
        pass