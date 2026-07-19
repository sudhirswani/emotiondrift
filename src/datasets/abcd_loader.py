import gzip
import json
from pathlib import Path

import pandas as pd

from src.datasets.base_loader import BaseDatasetLoader


class ABCDLoader(BaseDatasetLoader):
    """Loader for the ABCD customer support dataset."""

    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)

    def load(self) -> pd.DataFrame:

        with gzip.open(self.dataset_path, "rt", encoding="utf-8") as f:
            dataset = json.load(f)

        rows = []

        for split in ["train", "dev", "test"]:

            conversations = dataset[split]

            for conversation in conversations:

                conversation_id = conversation["convo_id"]

                for turn_index, turn in enumerate(conversation["original"]):

                    speaker = turn[0]
                    text = turn[1]

                    if speaker == "action":
                        continue
                    
                    if not text.strip():
                        continue

                    rows.append(
                        {
                            "conversation_id": conversation_id,
                            "turn": turn_index,
                            "speaker": speaker,
                            "text": text,
                            "dataset": "ABCD",
                            "split": split,
                        }
                    )

        from src.validation.conversation_validator import ConversationValidator

        df = pd.DataFrame(rows)

        ConversationValidator.validate(df)

        return df