import json
from pathlib import Path

import pandas as pd

from src.datasets.base_loader import BaseDatasetLoader
from src.validation.conversation_validator import ConversationValidator


class MultiWOZLoader(BaseDatasetLoader):
    """Loader for MultiWOZ 2.4 task-oriented dialogue dataset."""

    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)

    def load(self) -> pd.DataFrame:
        data_file = self.dataset_path / "data.json"
        test_file = self.dataset_path / "testListFile.json"
        val_file = self.dataset_path / "valListFile.json"

        with open(data_file, "r", encoding="utf-8") as f:
            dialogues = json.load(f)

        test_ids = self._load_id_file(test_file)
        val_ids = self._load_id_file(val_file)

        rows = []

        for conversation_id, dialogue in dialogues.items():
            split = self._get_split(conversation_id, val_ids, test_ids)
            turns = dialogue.get("log", [])

            for turn_index, turn in enumerate(turns):
                text = turn.get("text", "").strip()

                if not text:
                    continue

                speaker = self._infer_speaker(turn_index)

                rows.append(
                    {
                        "conversation_id": conversation_id,
                        "turn": turn_index,
                        "speaker": speaker,
                        "text": text,
                        "dataset": "MultiWOZ2.4",
                        "split": split,
                    }
                )

        df = pd.DataFrame(rows)

        ConversationValidator.validate(df)

        return df

    @staticmethod
    def _load_id_file(path: Path) -> set[str]:
        with open(path, "r", encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}

    @staticmethod
    def _get_split(
        conversation_id: str,
        val_ids: set[str],
        test_ids: set[str],
    ) -> str:
        if conversation_id in test_ids:
            return "test"

        if conversation_id in val_ids:
            return "dev"

        return "train"

    @staticmethod
    def _infer_speaker(turn_index: int) -> str:
        # MultiWOZ dialogues alternate:
        # even index = user, odd index = system
        if turn_index % 2 == 0:
            return "customer"

        return "agent"