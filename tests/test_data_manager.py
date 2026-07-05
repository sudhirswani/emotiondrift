import pandas as pd

from src.preprocessing.data_manager import DataManager

df = pd.DataFrame(
    {
        "text": [
            "I am happy",
            "I am sad"
        ],
        "label": [
            1,
            0
        ]
    }
)

DataManager.save_parquet(
    df,
    "data/interim/test.parquet"
)

df2 = DataManager.load_parquet(
    "data/interim/test.parquet"
)

print(df2)