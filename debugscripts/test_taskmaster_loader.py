from src.datasets.taskmaster_loader import TaskmasterLoader


DATASET_PATH = "data/raw/taskmaster"


def main() -> None:
    loader = TaskmasterLoader(DATASET_PATH)
    df = loader.load()

    print("=" * 80)
    print("TASKMASTER LOADER VALIDATION")
    print("=" * 80)

    print(f"Total rows          : {len(df)}")
    print(
        f"Total conversations : "
        f"{df['conversation_id'].nunique()}"
    )

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nSpeaker counts:")
    print(df["speaker"].value_counts())

    print("\nVersion conversation counts:")
    print(
        df.groupby("version")["conversation_id"]
        .nunique()
        .sort_index()
    )

    print("\nVersion turn counts:")
    print(
        df["version"]
        .value_counts()
        .sort_index()
    )

    print("\nSource file counts:")
    print(
        df["source_file"]
        .value_counts()
        .sort_index()
    )

    print("\nSample rows:")
    print(
        df[
            [
                "conversation_id",
                "turn",
                "speaker",
                "text",
                "version",
                "source_file",
            ]
        ].head(20).to_string(index=False)
    )

    invalid_speakers = set(
        df["speaker"].unique()
    ) - {"customer", "agent"}

    assert not invalid_speakers, (
        f"Invalid normalized speakers: {invalid_speakers}"
    )

    assert not df["conversation_id"].isna().any()
    assert not df["text"].isna().any()
    assert not df["text"].str.strip().eq("").any()

    duplicate_mask = df.duplicated(
        subset=["conversation_id", "turn"],
        keep=False,
    )

    duplicate_rows = df.loc[
        duplicate_mask,
        [
            "conversation_id",
            "turn",
            "speaker",
            "text",
            "version",
            "source_file",
        ],
    ].sort_values(
        ["conversation_id", "turn", "source_file"]
    )

    print("\nDuplicate conversation-turn rows:")
    print(duplicate_rows.to_string(index=False))

    exact_duplicates = df.duplicated(
        subset=[
            "conversation_id",
            "turn",
            "speaker",
            "text",
        ],
    ).sum()

    print(f"\nExact duplicate rows: {exact_duplicates}")

    assert not df.duplicated(
        subset=["conversation_id", "turn"]
    ).any(), "Duplicate conversation_id + turn combinations found."

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()