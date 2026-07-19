import pandas as pd

for dataset in ["abcd", "multiwoz24", "taskmaster"]:
    path = (
        f"data/processed/"
        f"{dataset}_training_dataset.parquet"
    )

    df = pd.read_parquet(path)

    static_columns = [
        column
        for column in df.columns
        if column.startswith("final_emotion_")
    ]

    print(
        dataset,
        "rows:",
        len(df),
        "final emotion columns:",
        len(static_columns),
        "has final intensity:",
        "final_intensity_score" in df.columns,
    )