from src.datasets.dataset_factory import DatasetFactory
from src.feature_engineering.emotion_prediction_transformer import (
    EmotionPredictionTransformer,
)

loader = DatasetFactory.create(
    "abcd",
    r"data/raw/abcd/abcd_v1.1.json.gz",
)

df = loader.load()

# Use only a small sample while testing
sample_df = df.head(10)

transformer = EmotionPredictionTransformer()

result = transformer.transform(sample_df)

print(result.columns)

print()

print(
    result[
        [
            "speaker",
            "text",
            "dominant_emotion",
        ]
    ]
)