import gzip
import json
from pprint import pprint

with gzip.open(
    r"data/raw/abcd/abcd_v1.1.json.gz",
    "rt",
    encoding="utf-8"
) as f:
    dataset = json.load(f)

conv = dataset["train"][0]

print(type(conv["original"]))
print(len(conv["original"]))

print()

pprint(conv["original"][0])

print()

pprint(conv["original"][1])