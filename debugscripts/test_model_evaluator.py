import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.model_evaluator import (
    ModelEvaluator,
)
from src.training.trainer import Trainer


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
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    dataframe = pd.read_parquet(
        DATASETS[args.dataset]
    )

    trainer = Trainer(
        dataset_path=DATASETS[args.dataset],
        dataset_name=args.dataset,
    )

    X, y = trainer.prepare_features(
        dataframe
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = trainer.split_data(
        X,
        y,
    )

    model = trainer.train_logistic_regression(
        X_train,
        y_train,
    )

    evaluator = ModelEvaluator(
        dataset_name=args.dataset,
    )

    report = evaluator.evaluate(
        model=model,
        X_test=X_test,
        y_test=y_test,
        model_name="Logistic Regression Test",
    )

    print("\nMetrics:")

    for name, value in (
        report["metrics"].items()
    ):
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()