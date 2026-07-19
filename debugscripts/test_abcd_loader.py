from src.datasets.dataset_factory import DatasetFactory
from src.profiling.dataset_profiler import DatasetProfiler

loader = DatasetFactory.create(
    "abcd",
    r"data/raw/abcd/abcd_v1.1.json.gz",
)

df = loader.load()

print(df.info())

from pprint import pprint

stats = DatasetProfiler.profile(df)

pprint(stats)