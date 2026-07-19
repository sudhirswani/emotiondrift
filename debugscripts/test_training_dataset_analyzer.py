import argparse
from pathlib import Path

import pandas as pd

from src.analysis.training_dataset_analyzer import (
    TrainingDatasetAnalyzer,
)


DATASETS = {
    "abcd": Path(
        "data/processed/"
        "abcd_training_dataset.parquet"
    ),
    "multiwoz24": Path(
        "data/processed/"
        "multiwoz24_training_dataset.parquet"
    ),
    "taskmaster": Path(
        "data/processed/"
        "taskmaster_training_dataset.parquet"
    ),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyse a prepared conversation training dataset."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataset_path = DATASETS[
        args.dataset
    ]

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    dataframe = pd.read_parquet(
        dataset_path
    )

    analyzer = TrainingDatasetAnalyzer(
        target_column="intervention_worthy",
        dataset_name=args.dataset,
    )

    report = analyzer.analyze(
        dataframe
    )

    print("\n" + "=" * 80)
    print("TRAINING DATASET ANALYSIS COMPLETE")
    print("=" * 80)

    print(
        f"Dataset         : "
        f"{report['dataset_name']}"
    )

    print(
        f"Total samples   : "
        f"{report['total_samples']}"
    )

    print(
        f"Class counts    : "
        f"{report['class_counts']}"
    )

    print(
        f"Positive rate   : "
        f"{report['positive_percentage']:.6f}%"
    )

    print(
        f"Eligibility     : "
        f"{report['eligibility']['status']}"
    )

    print(
        f"Estimated train : "
        f"{report['estimated_split']['train']}"
    )

    print(
        f"Estimated test  : "
        f"{report['estimated_split']['test']}"
    )

    if report["warnings"]:
        print("\nWarnings:")

        for warning in report["warnings"]:
            print(f"- {warning}")


if __name__ == "__main__":
    main()