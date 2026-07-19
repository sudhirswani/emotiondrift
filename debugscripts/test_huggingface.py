from datasets import load_dataset

dataset = load_dataset(
    "Salesforce/dialogstudio",
    "ABCD"
)

print(dataset)