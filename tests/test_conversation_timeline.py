from src.datasets.dataset_factory import DatasetFactory
from src.feature_engineering.conversation_timeline_generator import (
    ConversationTimelineGenerator,
)

loader = DatasetFactory.create(
    "abcd",
    r"data/raw/abcd/abcd_v1.1.json.gz",
)

df = loader.load()

timelines = ConversationTimelineGenerator.generate(df)

print("Total conversations:", len(timelines))

first_id = next(iter(timelines))

print(first_id)

for turn in timelines[first_id][:5]:
    print(turn)