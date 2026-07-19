from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.analysis.feature_importance_runner import (
    FeatureImportanceRunner,
)
from src.experiments.model_archive import (
    ExperimentModelArchive,
)


def make_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "drift_score": [
                0.1,
                0.2,
                0.3,
                0.8,
                0.9,
                1.0,
            ],
            "flow_variability": [
                0.2,
                0.3,
                0.2,
                1.2,
                1.3,
                1.4,
            ],
            "intervention_worthy": [
                0,
                0,
                0,
                1,
                1,
                1,
            ],
        }
    )


def make_model():
    X = [
        [0.1, 0.2],
        [0.2, 0.3],
        [0.3, 0.2],
        [0.8, 1.2],
        [0.9, 1.3],
        [1.0, 1.4],
    ]

    y = [
        0,
        0,
        0,
        1,
        1,
        1,
    ]

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    model.fit(
        X,
        y,
    )

    return model


def create_archive(
    tmp_path: Path,
):
    archive = ExperimentModelArchive(
        output_directory=tmp_path / "models"
    )

    archive.save(
        model=make_model(),
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="temporal",
        model_name="Logistic Regression",
        feature_columns=[
            "drift_score",
            "flow_variability",
        ],
        training_samples=6,
        positive_samples=3,
        negative_samples=3,
    )

    dataset_path = (
        tmp_path
        / "abcd.parquet"
    )

    make_dataset().to_parquet(
        dataset_path,
        index=False,
    )

    return archive, dataset_path


def build_runner(
    monkeypatch,
    tmp_path: Path,
):
    archive, dataset_path = create_archive(
        tmp_path
    )

    monkeypatch.setattr(
        FeatureImportanceRunner,
        "_validate_configuration",
        lambda self: None,
    )

    runner = FeatureImportanceRunner()

    runner.model_archive = archive

    runner.dataset_settings = {
        "abcd": {
            "display_name": "ABCD",
            "path": dataset_path,
        }
    }

    runner.selected_experiments = [
        {
            "dataset_key": "abcd",
            "feature_set": "temporal",
            "model_name": "Logistic Regression",
        }
    ]

    runner.test_size = 0.5
    runner.random_state = 42

    return runner


def test_dataset_path(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    path = runner._dataset_path(
        "abcd"
    )

    assert path.exists()


def test_load_feature_data(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = runner.model_archive.load_metadata(
        "abcd",
        "temporal",
        "Logistic Regression",
    )

    X, y = runner._load_feature_data(
        runner._dataset_path(
            "abcd"
        ),
        metadata,
    )

    assert X.shape == (
        6,
        2,
    )

    assert len(y) == 6


def test_held_out_split(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = runner.model_archive.load_metadata(
        "abcd",
        "temporal",
        "Logistic Regression",
    )

    X, y = runner._load_feature_data(
        runner._dataset_path(
            "abcd"
        ),
        metadata,
    )

    X_test, y_test = runner._held_out_data(
        X,
        y,
    )

    assert len(
        X_test
    ) == 3

    assert len(
        y_test
    ) == 3


def test_run_experiment(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    result = runner.run_experiment(
        dataset_key="abcd",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    assert not result.empty

    assert (
        "feature"
        in result.columns
    )


def test_run(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    results = runner.run()

    assert len(
        results
    ) == 1

    assert (
        "abcd__temporal__logistic_regression"
        in results
    )


def test_missing_feature_column(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = runner.model_archive.load_metadata(
        "abcd",
        "temporal",
        "Logistic Regression",
    )

    metadata[
        "feature_columns"
    ] = [
        "missing_feature"
    ]

    with pytest.raises(
        ValueError,
        match="missing archived model features",
    ):
        runner._load_feature_data(
            runner._dataset_path(
                "abcd"
            ),
            metadata,
        )