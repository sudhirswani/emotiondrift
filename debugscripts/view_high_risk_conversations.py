import argparse
from pathlib import Path

import pandas as pd


SUPPORTED_DATASETS = {
    "abcd": {
        "training_file": Path(
            "data/processed/abcd_training_dataset.parquet"
        ),
        "turns_file": Path(
            "data/processed/abcd_turns.parquet"
        ),
        "emotion_file": Path(
            "data/processed/abcd_emotion_turns.parquet"
        ),
        "output_file": Path(
            "data/processed/abcd_high_risk_conversations.txt"
        ),
    },
    "multiwoz24": {
        "training_file": Path(
            "data/processed/multiwoz24_training_dataset.parquet"
        ),
        "turns_file": Path(
            "data/processed/multiwoz24_turns.parquet"
        ),
        "emotion_file": Path(
            "data/processed/multiwoz24_emotion_turns.parquet"
        ),
        "output_file": Path(
            "data/processed/multiwoz24_high_risk_conversations.txt"
        ),
    },
    "taskmaster": {
        "training_file": Path(
            "data/processed/taskmaster_training_dataset.parquet"
        ),
        "turns_file": Path(
            "data/processed/taskmaster_turns.parquet"
        ),
        "emotion_file": Path(
            "data/processed/taskmaster_emotion_turns.parquet"
        ),
        "output_file": Path(
            "data/processed/taskmaster_high_risk_conversations.txt"
        ),
    },
}


def find_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def safe_value(
    row: pd.Series,
    column: str,
) -> str:
    if column not in row.index:
        return "N/A"

    value = row[column]

    if pd.isna(value):
        return "N/A"

    if isinstance(value, float):
        return f"{value:.6f}"

    return str(value)


def load_parquet(
    path: Path,
    description: str,
) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found: {path}"
        )

    return pd.read_parquet(path)


def build_emotion_lookup(
    emotion_df: pd.DataFrame,
) -> dict[tuple[str, int], dict]:
    if emotion_df.empty:
        return {}

    turn_column = find_column(
        emotion_df,
        [
            "turn",
            "turn_index",
            "raw_turn_index",
            "utterance_index",
            "index",
        ],
    )

    if turn_column is None:
        print(
            "Warning: no turn column found in emotion file. "
            "Emotion timeline values will be unavailable."
        )
        return {}

    lookup: dict[tuple[str, int], dict] = {}

    for _, row in emotion_df.iterrows():
        conversation_id = str(
            row["conversation_id"]
        )

        try:
            turn_number = int(
                row[turn_column]
            )
        except (TypeError, ValueError):
            continue

        lookup[
            (conversation_id, turn_number)
        ] = row.to_dict()

    return lookup


def get_dominant_emotion(
    emotion_row: dict,
) -> str:
    for column in [
        "dominant_emotion",
        "predicted_emotion",
        "emotion",
        "label",
    ]:
        value = emotion_row.get(column)

        if value is not None and not pd.isna(value):
            return str(value)

    excluded_columns = {
        "conversation_id",
        "turn",
        "turn_index",
        "raw_turn_index",
        "utterance_index",
        "index",
        "speaker",
        "role",
        "text",
        "dataset",
        "split",
        "version",
        "source_file",
        "dominant_emotion",
        "emotion_drift",
        "emotion_changed",
        "intensity_score",
    }

    possible_emotion_columns = []

    for column, value in emotion_row.items():
        if column in excluded_columns:
            continue

        if isinstance(value, (int, float)) and not pd.isna(value):
            possible_emotion_columns.append(column)

    if not possible_emotion_columns:
        return "N/A"

    return max(
        possible_emotion_columns,
        key=lambda column: emotion_row[column],
    )


def get_emotion_score(
    emotion_row: dict,
    emotion: str,
) -> str:
    if emotion == "N/A":
        return "N/A"

    value = emotion_row.get(emotion)

    if value is None or pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def format_numeric(
    value,
) -> str:
    if value is None or pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def append_line(
    output_lines: list[str],
    text: str = "",
) -> None:
    output_lines.append(text)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Display and export intervention-worthy "
            "conversation reports."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(SUPPORTED_DATASETS),
        help=(
            "Dataset to inspect: "
            "abcd, multiwoz24, or taskmaster."
        ),
    )

    parser.add_argument(
        "--customer-only",
        action="store_true",
        help=(
            "Display only customer/user turns. "
            "By default, all available turns are shown."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset_name = args.dataset
    paths = SUPPORTED_DATASETS[dataset_name]

    training_file = paths["training_file"]
    turns_file = paths["turns_file"]
    emotion_file = paths["emotion_file"]
    output_file = paths["output_file"]

    training_df = load_parquet(
        training_file,
        f"{dataset_name} training dataset",
    )

    turns_df = load_parquet(
        turns_file,
        f"{dataset_name} turns dataset",
    )

    if emotion_file.exists():
        emotion_df = pd.read_parquet(
            emotion_file
        )
    else:
        print(
            f"Warning: emotion turns file not found: "
            f"{emotion_file}"
        )
        emotion_df = pd.DataFrame()

    training_df["conversation_id"] = (
        training_df["conversation_id"]
        .astype(str)
        .str.strip()
    )

    turns_df["conversation_id"] = (
        turns_df["conversation_id"]
        .astype(str)
        .str.strip()
    )

    if not emotion_df.empty:
        emotion_df["conversation_id"] = (
            emotion_df["conversation_id"]
            .astype(str)
            .str.strip()
        )

    print("\nTraining columns:")
    print(training_df.columns.tolist())

    print("\nTurns columns:")
    print(turns_df.columns.tolist())

    if not emotion_df.empty:
        print("\nEmotion columns:")
        print(emotion_df.columns.tolist())

    required_training_columns = {
        "conversation_id",
        "intervention_worthy",
    }

    missing_training_columns = (
        required_training_columns
        - set(training_df.columns)
    )

    if missing_training_columns:
        raise KeyError(
            "Missing required training columns: "
            f"{sorted(missing_training_columns)}"
        )

    if "conversation_id" not in turns_df.columns:
        raise KeyError(
            "Turns dataset does not contain "
            "'conversation_id'."
        )

    text_column = find_column(
        turns_df,
        [
            "text",
            "utterance",
            "utterance_text",
            "customer_text",
            "message",
            "message_text",
            "content",
        ],
    )

    if text_column is None:
        raise KeyError(
            "No text column found in turns dataset. "
            f"Available columns: {turns_df.columns.tolist()}"
        )

    turn_column = find_column(
        turns_df,
        [
            "turn",
            "turn_index",
            "raw_turn_index",
            "utterance_index",
            "index",
        ],
    )

    speaker_column = find_column(
        turns_df,
        [
            "speaker",
            "role",
            "sender",
        ],
    )

    if turn_column is None:
        turns_df = turns_df.copy()

        turns_df["_display_turn"] = (
            turns_df.groupby(
                "conversation_id",
                sort=False,
            ).cumcount()
        )

        turn_column = "_display_turn"

    turns_df = turns_df.sort_values(
        [
            "conversation_id",
            turn_column,
        ]
    )

    positive_df = training_df[
        training_df["intervention_worthy"] == 1
    ].copy()

    print(
        f"\nDataset                : {dataset_name}"
    )
    print(
        f"Total conversations    : {len(training_df)}"
    )
    print(
        f"High-risk conversations: {len(positive_df)}"
    )

    if positive_df.empty:
        print(
            "No intervention-worthy conversations found."
        )
        return

    emotion_lookup = build_emotion_lookup(
        emotion_df
    )

    metadata_columns = [
        "dataset",
        "split",
        "version",
        "source_file",
        "turn_count",
        "customer_turn_count",
        "agent_turn_count",
    ]

    feature_columns = [
        "drift_score",
        "emotion_drift_score",
        "max_drift",
        "drift_variance",
        "flow_variability",
        "emotion_change_rate",
        "mean_intensity",
        "max_intensity",
        "intensity_variance",
        "customer_mean_drift",
        "agent_mean_drift",
        "coping_count",
        "distress_count",
        "intervention_worthy",
    ]

    output_lines: list[str] = []

    append_line(
        output_lines,
        "=" * 120,
    )
    append_line(
        output_lines,
        (
            f"{dataset_name.upper()} "
            "HIGH-RISK CONVERSATIONS"
        ),
    )
    append_line(
        output_lines,
        "=" * 120,
    )
    append_line(
        output_lines,
        f"Total conversations     : {len(training_df)}",
    )
    append_line(
        output_lines,
        f"High-risk conversations : {len(positive_df)}",
    )

    for sequence_number, (
        _,
        label_row,
    ) in enumerate(
        positive_df.iterrows(),
        start=1,
    ):
        conversation_id = str(
            label_row["conversation_id"]
        )

        conversation_turns = turns_df[
            turns_df["conversation_id"]
            == conversation_id
        ].copy()

        if speaker_column is not None:
            normalized_speakers = (
                conversation_turns[speaker_column]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            full_customer_count = int(
                normalized_speakers.isin(
                    ["customer", "user"]
                ).sum()
            )

            full_agent_count = int(
                normalized_speakers.isin(
                    ["agent", "assistant", "system"]
                ).sum()
            )
        else:
            full_customer_count = len(conversation_turns)
            full_agent_count = 0


        if conversation_turns.empty:
            print(
                "Warning: no turns found for ABCD conversation "
                f"{conversation_id}"
            )

        if (
            args.customer_only
            and speaker_column is not None
            and not conversation_turns.empty
        ):
            normalized_speakers = (
                conversation_turns[speaker_column]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            conversation_turns = conversation_turns[
                normalized_speakers.isin(
                    [
                        "customer",
                        "user",
                    ]
                )
            ]

        append_line(output_lines)
        append_line(
            output_lines,
            "=" * 120,
        )
        append_line(
            output_lines,
            f"HIGH RISK #{sequence_number}",
        )
        append_line(
            output_lines,
            "=" * 120,
        )
        append_line(
            output_lines,
            f"Conversation ID : {conversation_id}",
        )

        append_line(output_lines)
        append_line(
            output_lines,
            "Metadata",
        )
        append_line(
            output_lines,
            "-" * 120,
        )

        metadata_found = False

        for column in metadata_columns:
            if (
                column in label_row.index
                and pd.notna(label_row[column])
            ):
                append_line(
                    output_lines,
                    (
                        f"{column:<24}: "
                        f"{safe_value(label_row, column)}"
                    ),
                )
                metadata_found = True

        if not metadata_found:
            append_line(
                output_lines,
                "No metadata fields available.",
            )
        
        append_line(
            output_lines,
            f"full_customer_turns     : {full_customer_count}",
        )

        append_line(
            output_lines,
            f"full_agent_turns        : {full_agent_count}",
        )

        append_line(
            output_lines,
            f"full_conversation_turns : {len(conversation_turns)}",
        )

        append_line(output_lines)
        append_line(
            output_lines,
            "Label and Feature Values",
        )
        append_line(
            output_lines,
            "-" * 120,
        )

        feature_found = False

        for column in feature_columns:
            if column in label_row.index:
                append_line(
                    output_lines,
                    (
                        f"{column:<24}: "
                        f"{safe_value(label_row, column)}"
                    ),
                )
                feature_found = True

        if not feature_found:
            append_line(
                output_lines,
                "No recognized feature columns available.",
            )

        append_line(output_lines)
        append_line(
            output_lines,
            "Emotion Timeline",
        )
        append_line(
            output_lines,
            "-" * 120,
        )

        if conversation_turns.empty:
            append_line(
                output_lines,
                "No matching turns found.",
            )
            continue

        for _, turn_row in conversation_turns.iterrows():
            try:
                turn_number = int(
                    turn_row[turn_column]
                )
            except (TypeError, ValueError):
                turn_number = 0

            if speaker_column is not None:
                speaker = str(
                    turn_row[speaker_column]
                )
            else:
                speaker = "customer"

            emotion_row = emotion_lookup.get(
                (
                    conversation_id,
                    turn_number,
                ),
                {},
            )

            dominant_emotion = (
                get_dominant_emotion(
                    emotion_row
                )
                if emotion_row
                else "N/A"
            )

            emotion_score = (
                get_emotion_score(
                    emotion_row,
                    dominant_emotion,
                )
                if emotion_row
                else "N/A"
            )

            drift = format_numeric(
                emotion_row.get(
                    "emotion_drift"
                )
            )

            intensity = format_numeric(
                emotion_row.get(
                    "intensity_score"
                )
            )

            append_line(
                output_lines,
                (
                    f"Turn {turn_number:02d} | "
                    f"{speaker.upper():10} | "
                    f"emotion={dominant_emotion:<16} | "
                    f"score={emotion_score:<8} | "
                    f"drift={drift:<8} | "
                    f"intensity={intensity}"
                ),
            )

        append_line(output_lines)
        append_line(
            output_lines,
            "Conversation Text",
        )
        append_line(
            output_lines,
            "-" * 120,
        )

        for _, turn_row in conversation_turns.iterrows():
            try:
                turn_number = int(
                    turn_row[turn_column]
                )
            except (TypeError, ValueError):
                turn_number = 0

            if speaker_column is not None:
                speaker = str(
                    turn_row[speaker_column]
                )
            else:
                speaker = "customer"

            text = str(
                turn_row[text_column]
            ).strip()

            append_line(
                output_lines,
                (
                    f"[{turn_number:02d}] "
                    f"{speaker.upper():10}: "
                    f"{text}"
                ),
            )

    append_line(output_lines)
    append_line(
        output_lines,
        "=" * 120,
    )
    append_line(
        output_lines,
        (
            f"Displayed {len(positive_df)} "
            "high-risk conversations."
        ),
    )
    append_line(
        output_lines,
        "=" * 120,
    )

    output_text = "\n".join(
        output_lines
    )

    print("\n")
    print(output_text)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file.write_text(
        output_text,
        encoding="utf-8",
    )

    print(
        f"\nSaved report to: {output_file}"
    )


if __name__ == "__main__":
    main()