import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.datasets.base_loader import BaseDatasetLoader
from src.utils.logger import Logger
from src.validation.conversation_validator import ConversationValidator


logger = Logger.get_logger(__name__)


class TaskmasterLoader(BaseDatasetLoader):
    """
    Unified loader for Taskmaster TM1, TM2, TM3, and TM4.

    Expected directory structure:

    data/raw/taskmaster/
        tm1/
            self-dialogs.json
            woz-dialogs.json
        tm2/
            flights.json
            food-ordering.json
            ...
        tm3/
            data_00.json
            data_01.json
            ...
        tm4/
            data_00.json
            data_01.json
            ...
    """

    SUPPORTED_VERSIONS = ("tm1", "tm2", "tm3", "tm4")

    def __init__(
        self,
        dataset_path: str,
        versions: list[str] | None = None,
    ):
        self.dataset_path = Path(dataset_path)

        if versions is None:
            versions = ["TM1", "TM2", "TM3", "TM4"]

        self.versions = {
            version.upper()
            for version in versions
        }

    def load(self) -> pd.DataFrame:
        """
        Load all available Taskmaster versions and return the unified
        turn-level dataframe expected by the conversation pipeline.
        """

        self._validate_dataset_directory()

        rows: list[dict[str, Any]] = []

        for version in self.SUPPORTED_VERSIONS:
            if version.upper() not in self.versions:
                continue
            
            version_rows = self._load_version(version)
            rows.extend(version_rows)

        if not rows:
            raise ValueError(
                "No valid Taskmaster conversations were loaded from "
                f"{self.dataset_path}"
            )

        df = pd.DataFrame(rows)

        df = df.sort_values(
            by=["conversation_id", "turn"],
        ).reset_index(drop=True)

        ConversationValidator.validate(df)

        self._log_summary(df)

        return df

    def _validate_dataset_directory(self) -> None:
        """Validate that the Taskmaster root directory exists."""

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Taskmaster dataset directory not found: "
                f"{self.dataset_path}"
            )

        if not self.dataset_path.is_dir():
            raise NotADirectoryError(
                f"Taskmaster dataset path is not a directory: "
                f"{self.dataset_path}"
            )

    def _load_version(
        self,
        version: str,
    ) -> list[dict[str, Any]]:
        """Load all JSON files belonging to one Taskmaster version."""

        version_path = self.dataset_path / version

        if not version_path.exists():
            logger.warning(
                "Taskmaster version directory not found; skipping: %s",
                version_path,
            )
            return []

        json_files = sorted(version_path.glob("*.json"))

        if not json_files:
            logger.warning(
                "No JSON files found for Taskmaster %s in %s",
                version.upper(),
                version_path,
            )
            return []

        logger.info(
            "Loading Taskmaster %s from %d JSON file(s)",
            version.upper(),
            len(json_files),
        )

        rows: list[dict[str, Any]] = []

        for json_file in json_files:
            file_rows = self._load_file(
                file_path=json_file,
                version=version,
            )
            rows.extend(file_rows)

            logger.info(
                "Loaded %d valid turns from %s",
                len(file_rows),
                json_file.name,
            )

        return rows
    
    @staticmethod
    def _conversation_fingerprint(
        conversation: dict[str, Any],
    ) -> str:
        """
        Create a stable fingerprint from speaker/text sequence.

        Annotation differences are intentionally ignored because they are
        not used by the emotion-drift pipeline.
        """

        utterances = conversation.get("utterances", [])

        normalized_turns = []

        for utterance in utterances:
            if not isinstance(utterance, dict):
                continue

            speaker = str(
                utterance.get("speaker", "")
            ).strip().lower()

            text = str(
                utterance.get("text", "")
            ).strip()

            normalized_turns.append(
                {
                    "speaker": speaker,
                    "text": text,
                }
            )

        return json.dumps(
            normalized_turns,
            ensure_ascii=False,
            sort_keys=True,
        )

    def _load_file(
        self,
        file_path: Path,
        version: str,
    ) -> list[dict[str, Any]]:
        """Load and normalize one Taskmaster JSON file."""

        try:
            with file_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                conversations = json.load(file)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in Taskmaster file: {file_path}"
            ) from exc

        if not isinstance(conversations, list):
            raise ValueError(
                f"Expected a JSON list in {file_path}, "
                f"but received {type(conversations).__name__}"
            )

        rows: list[dict[str, Any]] = []

        seen_fingerprints: set[str] = set()

        for conversation_number, conversation in enumerate(conversations):
            fingerprint = self._conversation_fingerprint(conversation)

            if fingerprint in seen_fingerprints:
                logger.debug(
                    "Skipping exact duplicate conversation in %s at position %d",
                    file_path.name,
                    conversation_number,
                )
                continue

            seen_fingerprints.add(fingerprint)

            conversation_rows = self._parse_conversation(
                conversation=conversation,
                version=version,
                source_file=file_path.name,
                conversation_number=conversation_number,
            )

            rows.extend(conversation_rows)

        return rows

    def _parse_conversation(
            self,
            conversation: dict[str, Any],
            version: str,
            source_file: str,
            conversation_number: int,
        ) -> list[dict[str, Any]]:
        """Convert one Taskmaster conversation to unified turn rows."""

        raw_conversation_id = conversation.get("conversation_id")

        if not raw_conversation_id:
            logger.warning(
                "Skipping conversation without conversation_id "
                "in %s/%s",
                version,
                source_file,
            )
            return []

        utterances = conversation.get("utterances", [])

        if not isinstance(utterances, list):
            logger.warning(
                "Skipping malformed utterances for conversation %s",
                raw_conversation_id,
            )
            return []

        # Prefixing prevents accidental ID collisions between
        # different Taskmaster versions.
        source_stem = Path(source_file).stem

        conversation_id = (
            f"{version.upper()}_"
            f"{source_stem}_"
            f"{conversation_number:06d}_"
            f"{raw_conversation_id}"
        )

        rows: list[dict[str, Any]] = []

        for fallback_index, utterance in enumerate(utterances):
            if not isinstance(utterance, dict):
                continue

            text = str(
                utterance.get("text", "")
            ).strip()

            if not text:
                continue

            raw_speaker = str(
                utterance.get("speaker", "")
            ).strip()

            speaker = self._normalize_speaker(raw_speaker)

            if speaker is None:
                logger.warning(
                    "Skipping unknown speaker '%s' in conversation %s",
                    raw_speaker,
                    conversation_id,
                )
                continue

            # Use sequence position as the canonical turn number.
            # Dataset-provided indices are retained separately for auditing.
            turn = fallback_index

            raw_turn_index = self._get_turn_index(
                utterance=utterance,
                fallback_index=fallback_index,
            )

            rows.append(
                {
                    "conversation_id": conversation_id,
                    "turn": turn,
                    "raw_turn_index": raw_turn_index,
                    "speaker": speaker,
                    "text": text,
                    "dataset": "Taskmaster",
                    "split": "train",
                    "version": version.upper(),
                    "source_file": source_file,
                }
            )

        return rows

    @staticmethod
    def _normalize_speaker(
        speaker: str,
    ) -> str | None:
        """
        Normalize speaker names across Taskmaster versions.

        TM1/TM2:
            USER, ASSISTANT

        TM3/TM4:
            user, assistant
        """

        normalized = speaker.strip().lower()

        speaker_mapping = {
            "user": "customer",
            "customer": "customer",
            "assistant": "agent",
            "agent": "agent",
            "system": "agent",
        }

        return speaker_mapping.get(normalized)

    @staticmethod
    def _get_turn_index(
        utterance: dict[str, Any],
        fallback_index: int,
    ) -> int:
        """Return a safe, non-negative integer turn index."""

        raw_index = utterance.get(
            "index",
            fallback_index,
        )

        try:
            turn_index = int(raw_index)
        except (TypeError, ValueError):
            turn_index = fallback_index

        if turn_index < 0:
            return fallback_index

        return turn_index

    @staticmethod
    def _log_summary(df: pd.DataFrame) -> None:
        """Log Taskmaster loading statistics."""

        logger.info("=" * 60)
        logger.info("Taskmaster Dataset Loading Summary")
        logger.info("=" * 60)

        logger.info(
            "Total conversations: %d",
            df["conversation_id"].nunique(),
        )

        logger.info(
            "Total turns: %d",
            len(df),
        )

        logger.info(
            "Speaker distribution: %s",
            df["speaker"].value_counts().to_dict(),
        )

        logger.info(
            "Version distribution: %s",
            df.groupby("version")["conversation_id"]
            .nunique()
            .to_dict(),
        )