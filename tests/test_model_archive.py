import json
from pathlib import Path

import pytest
from sklearn.linear_model import LogisticRegression

from src.experiments.model_archive import (
    ExperimentModelArchive,
)


def make_fitted_model() -> LogisticRegression:
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    X = [
        [0.1, 0.2],
        [0.2, 0.3],
        [0.8, 0.9],
        [0.9, 1.0],
    ]

    y = [
        0,
        0,
        1,
        1,
    ]

    model.fit(
        X,
        y,
    )

    return model


def make_archive(
    tmp_path: Path,
) -> ExperimentModelArchive:
    return ExperimentModelArchive(
        output_directory=tmp_path
    )


def test_safe_name_normalizes_display_text():
    result = ExperimentModelArchive._safe_name(
        "Taskmaster TM1-TM4 / Combined"
    )

    assert result == (
        "taskmaster_tm1_tm4_combined"
    )


def test_save_creates_model_and_metadata_files(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    model_path, metadata_path = archive.save(
        model=model,
        dataset_key="taskmaster",
        dataset_name="Taskmaster TM1-TM4",
        feature_set="temporal",
        model_name="Logistic Regression",
        feature_columns=[
            "drift_score",
            "flow_variability",
        ],
        training_samples=100,
        positive_samples=10,
        negative_samples=90,
        metrics={
            "pr_auc": 0.31,
            "f1": 0.14,
        },
    )

    assert model_path.exists()
    assert metadata_path.exists()

    assert model_path == (
        tmp_path
        / "taskmaster"
        / "temporal_logistic_regression.joblib"
    )

    assert metadata_path == (
        tmp_path
        / "taskmaster"
        / "temporal_logistic_regression.json"
    )


def test_saved_model_can_be_loaded(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    archive.save(
        model=model,
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="static",
        model_name="Logistic Regression",
        feature_columns=[
            "final_emotion_anger",
            "final_emotion_neutral",
        ],
        training_samples=20,
        positive_samples=4,
        negative_samples=16,
    )

    loaded_model = archive.load_model(
        dataset_key="abcd",
        feature_set="static",
        model_name="Logistic Regression",
    )

    assert isinstance(
        loaded_model,
        LogisticRegression,
    )

    assert loaded_model.predict(
        [
            [0.1, 0.2],
            [0.9, 1.0],
        ]
    ).tolist() == [
        0,
        1,
    ]


def test_metadata_contains_expected_values(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    _, metadata_path = archive.save(
        model=model,
        dataset_key="multiwoz24",
        dataset_name="MultiWOZ 2.4",
        feature_set="combined",
        model_name="Random Forest",
        feature_columns=[
            "drift_score",
            "distress_count",
        ],
        training_samples=50,
        positive_samples=5,
        negative_samples=45,
        metrics={
            "pr_auc": 0.75,
        },
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8",
        )
    )

    assert metadata["dataset_key"] == (
        "multiwoz24"
    )

    assert metadata["dataset_name"] == (
        "MultiWOZ 2.4"
    )

    assert metadata["feature_set"] == (
        "combined"
    )

    assert metadata["model_name"] == (
        "Random Forest"
    )

    assert metadata["feature_columns"] == [
        "drift_score",
        "distress_count",
    ]

    assert metadata["feature_count"] == 2
    assert metadata["training_samples"] == 50
    assert metadata["positive_samples"] == 5
    assert metadata["negative_samples"] == 45

    assert metadata["positive_rate"] == (
        pytest.approx(0.10)
    )

    assert metadata["metrics"]["pr_auc"] == (
        pytest.approx(0.75)
    )

    assert metadata["model_file"] == (
        "combined_random_forest.joblib"
    )

    assert "created_at" in metadata


def test_load_metadata_returns_dictionary(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    archive.save(
        model=model,
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="temporal",
        model_name="Logistic Regression",
        feature_columns=[
            "drift_score",
            "flow_variability",
        ],
        training_samples=12,
        positive_samples=2,
        negative_samples=10,
    )

    metadata = archive.load_metadata(
        dataset_key="abcd",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    assert isinstance(
        metadata,
        dict,
    )

    assert metadata["dataset_key"] == "abcd"

    assert metadata["feature_count"] == 2


def test_overwrite_false_rejects_existing_archive(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    arguments = {
        "model": model,
        "dataset_key": "abcd",
        "dataset_name": "ABCD",
        "feature_set": "temporal",
        "model_name": "Logistic Regression",
        "feature_columns": [
            "drift_score",
            "flow_variability",
        ],
        "training_samples": 20,
        "positive_samples": 4,
        "negative_samples": 16,
    }

    archive.save(
        **arguments
    )

    with pytest.raises(
        FileExistsError,
        match="already exists",
    ):
        archive.save(
            **arguments,
            overwrite=False,
        )


def test_overwrite_true_replaces_existing_archive(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    first_model = make_fitted_model()
    second_model = make_fitted_model()

    archive.save(
        model=first_model,
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="lexical",
        model_name="Logistic Regression",
        feature_columns=[
            "coping_count",
            "distress_count",
        ],
        training_samples=20,
        positive_samples=4,
        negative_samples=16,
        metrics={
            "pr_auc": 0.10,
        },
    )

    archive.save(
        model=second_model,
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="lexical",
        model_name="Logistic Regression",
        feature_columns=[
            "coping_count",
            "distress_count",
        ],
        training_samples=20,
        positive_samples=4,
        negative_samples=16,
        metrics={
            "pr_auc": 0.20,
        },
        overwrite=True,
    )

    metadata = archive.load_metadata(
        dataset_key="abcd",
        feature_set="lexical",
        model_name="Logistic Regression",
    )

    assert metadata["metrics"]["pr_auc"] == (
        pytest.approx(0.20)
    )


@pytest.mark.parametrize(
    (
        "training_samples",
        "positive_samples",
        "negative_samples",
        "expected_message",
    ),
    [
        (
            0,
            0,
            0,
            "greater than zero",
        ),
        (
            10,
            -1,
            11,
            "cannot be negative",
        ),
        (
            10,
            3,
            6,
            "must equal training_samples",
        ),
    ],
)
def test_rejects_invalid_class_counts(
    tmp_path: Path,
    training_samples: int,
    positive_samples: int,
    negative_samples: int,
    expected_message: str,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        archive.save(
            model=model,
            dataset_key="abcd",
            dataset_name="ABCD",
            feature_set="temporal",
            model_name="Logistic Regression",
            feature_columns=[
                "drift_score",
            ],
            training_samples=training_samples,
            positive_samples=positive_samples,
            negative_samples=negative_samples,
        )


def test_rejects_missing_model(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="missing model",
    ):
        archive.save(
            model=None,
            dataset_key="abcd",
            dataset_name="ABCD",
            feature_set="temporal",
            model_name="Logistic Regression",
            feature_columns=[
                "drift_score",
            ],
            training_samples=10,
            positive_samples=2,
            negative_samples=8,
        )


def test_rejects_empty_feature_columns(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    model = make_fitted_model()

    with pytest.raises(
        ValueError,
        match="without feature columns",
    ):
        archive.save(
            model=model,
            dataset_key="abcd",
            dataset_name="ABCD",
            feature_set="temporal",
            model_name="Logistic Regression",
            feature_columns=[],
            training_samples=10,
            positive_samples=2,
            negative_samples=8,
        )


def test_load_missing_model_raises_file_not_found(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="model was not found",
    ):
        archive.load_model(
            dataset_key="missing",
            feature_set="temporal",
            model_name="Logistic Regression",
        )


def test_load_missing_metadata_raises_file_not_found(
    tmp_path: Path,
):
    archive = make_archive(
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="metadata was not found",
    ):
        archive.load_metadata(
            dataset_key="missing",
            feature_set="temporal",
            model_name="Logistic Regression",
        )