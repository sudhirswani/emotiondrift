from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.evaluation.threshold_optimization_runner import (
    ThresholdOptimizationRunner,
)
from src.evaluation.threshold_optimizer import (
    ThresholdOptimizer,
)
from src.experiments.model_archive import (
    ExperimentModelArchive,
)


def make_dataset(
    negative_count: int = 40,
    positive_count: int = 10,
) -> pd.DataFrame:
    """
    Create a small binary dataset with enough positive samples
    for stratified train/test splitting and validation folds.
    """

    negative_drift = np.linspace(
        0.05,
        0.40,
        negative_count,
    )

    positive_drift = np.linspace(
        0.55,
        0.95,
        positive_count,
    )

    negative_variability = np.linspace(
        0.10,
        0.80,
        negative_count,
    )

    positive_variability = np.linspace(
        1.00,
        1.80,
        positive_count,
    )

    return pd.DataFrame(
        {
            "drift_score": np.concatenate(
                [
                    negative_drift,
                    positive_drift,
                ]
            ),
            "flow_variability": np.concatenate(
                [
                    negative_variability,
                    positive_variability,
                ]
            ),
            "intervention_worthy": (
                [0] * negative_count
                + [1] * positive_count
            ),
        }
    )


def make_fitted_model(
    dataframe: pd.DataFrame,
) -> LogisticRegression:
    X = dataframe[
        [
            "drift_score",
            "flow_variability",
        ]
    ]

    y = dataframe[
        "intervention_worthy"
    ]

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )

    model.fit(
        X,
        y,
    )

    return model


def create_test_files(
    tmp_path: Path,
) -> tuple[
    ExperimentModelArchive,
    Path,
]:
    dataframe = make_dataset()

    dataset_path = (
        tmp_path
        / "abcd_training_dataset.parquet"
    )

    dataframe.to_parquet(
        dataset_path,
        index=False,
    )

    archive = ExperimentModelArchive(
        output_directory=(
            tmp_path
            / "models"
        )
    )

    archive.save(
        model=make_fitted_model(
            dataframe
        ),
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="temporal",
        model_name="Logistic Regression",
        feature_columns=[
            "drift_score",
            "flow_variability",
        ],
        training_samples=len(
            dataframe
        ),
        positive_samples=int(
            dataframe[
                "intervention_worthy"
            ].sum()
        ),
        negative_samples=int(
            (
                dataframe[
                    "intervention_worthy"
                ]
                == 0
            ).sum()
        ),
    )

    return archive, dataset_path


def build_runner(
    monkeypatch,
    tmp_path: Path,
) -> ThresholdOptimizationRunner:
    archive, dataset_path = create_test_files(
        tmp_path
    )

    # Bypass configuration loading during unit tests.
    monkeypatch.setattr(
        ThresholdOptimizationRunner,
        "_validate_configuration",
        lambda self: None,
    )

    runner = ThresholdOptimizationRunner()

    runner.selected_experiments = [
        {
            "dataset_key": "abcd",
            "feature_set": "temporal",
            "model_name": "Logistic Regression",
        }
    ]

    runner.dataset_settings = {
        "abcd": {
            "display_name": "ABCD",
            "path": dataset_path,
        }
    }

    runner.test_size = 0.20
    runner.random_state = 42
    runner.validation_folds = 4
    runner.model_archive = archive

    runner.optimizer = ThresholdOptimizer(
        objective="f1",
        minimum_recall=0.0,
        output_directory=(
            tmp_path
            / "threshold_reports"
        ),
    )

    return runner


def load_runner_data(
    runner: ThresholdOptimizationRunner,
) -> tuple[
    pd.DataFrame,
    pd.Series,
]:
    metadata = runner.model_archive.load_metadata(
        dataset_key="abcd",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    return runner._load_feature_data(
        dataset_path=runner._dataset_path(
            "abcd"
        ),
        metadata=metadata,
    )


def test_dataset_path_exists(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    dataset_path = runner._dataset_path(
        "abcd"
    )

    assert dataset_path.exists()
    assert dataset_path.name == (
        "abcd_training_dataset.parquet"
    )


def test_load_feature_data_uses_archived_columns(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    X, y = load_runner_data(
        runner
    )

    assert X.columns.tolist() == [
        "drift_score",
        "flow_variability",
    ]

    assert len(X) == 50
    assert len(y) == 50
    assert int((y == 1).sum()) == 10


def test_split_data_is_reproducible_and_stratified(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    X, y = load_runner_data(
        runner
    )

    first_split = runner._split_data(
        X,
        y,
    )

    second_split = runner._split_data(
        X,
        y,
    )

    (
        X_train_first,
        X_test_first,
        y_train_first,
        y_test_first,
    ) = first_split

    (
        X_train_second,
        X_test_second,
        y_train_second,
        y_test_second,
    ) = second_split

    assert X_train_first.index.tolist() == (
        X_train_second.index.tolist()
    )

    assert X_test_first.index.tolist() == (
        X_test_second.index.tolist()
    )

    assert y_train_first.index.tolist() == (
        y_train_second.index.tolist()
    )

    assert y_test_first.index.tolist() == (
        y_test_second.index.tolist()
    )

    assert len(y_train_first) == 40
    assert len(y_test_first) == 10

    assert int(
        (y_train_first == 1).sum()
    ) == 8

    assert int(
        (y_test_first == 1).sum()
    ) == 2


def test_out_of_fold_probabilities_cover_all_training_rows(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    X, y = load_runner_data(
        runner
    )

    (
        X_train,
        _,
        y_train,
        _,
    ) = runner._split_data(
        X,
        y,
    )

    model_template = (
        runner.model_archive.load_model(
            dataset_key="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    probabilities = (
        runner._out_of_fold_probabilities(
            model_template=model_template,
            X_train=X_train,
            y_train=y_train,
        )
    )

    assert len(probabilities) == len(
        y_train
    )

    assert probabilities.index.tolist() == (
        y_train.index.tolist()
    )

    assert not probabilities.isna().any()

    assert (
        (probabilities >= 0.0)
        & (probabilities <= 1.0)
    ).all()


def test_positive_probability_returns_one_score_per_row(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    X, y = load_runner_data(
        runner
    )

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )

    model.fit(
        X,
        y,
    )

    probabilities = runner._positive_probability(
        model,
        X,
    )

    assert len(probabilities) == len(X)

    assert (
        (probabilities >= 0.0)
        & (probabilities <= 1.0)
    ).all()


def test_run_experiment_returns_default_and_optimized_rows(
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

    assert result["dataset_key"] == "abcd"

    assert (
        result["feature_set"]
        == "temporal"
    )

    assert (
        result["model_name"]
        == "Logistic Regression"
    )

    assert (
        0.0
        <= result["optimized_threshold"]
        <= 1.0
    )

    comparison = result[
        "test_comparison"
    ]

    assert comparison[
        "threshold_type"
    ].tolist() == [
        "default",
        "optimized",
    ]

    assert len(comparison) == 2

    for path in result[
        "output_paths"
    ].values():
        assert path.exists()


def test_run_executes_configured_experiments(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    results = runner.run()

    assert len(results) == 1

    assert (
        "abcd__temporal__logistic_regression"
        in results
    )


def test_missing_archived_feature_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = runner.model_archive.load_metadata(
        dataset_key="abcd",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    metadata["feature_columns"] = [
        "missing_feature"
    ]

    with pytest.raises(
        ValueError,
        match=(
            "missing archived model features"
        ),
    ):
        runner._load_feature_data(
            dataset_path=runner._dataset_path(
                "abcd"
            ),
            metadata=metadata,
        )


def test_excessive_validation_folds_are_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    X, y = load_runner_data(
        runner
    )

    (
        X_train,
        _,
        y_train,
        _,
    ) = runner._split_data(
        X,
        y,
    )

    runner.validation_folds = 9

    model_template = (
        runner.model_archive.load_model(
            dataset_key="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    with pytest.raises(
        ValueError,
        match="minority-class samples",
    ):
        runner._out_of_fold_probabilities(
            model_template=model_template,
            X_train=X_train,
            y_train=y_train,
        )


def test_classifier_without_predict_proba_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    class NoProbabilityClassifier:
        pass

    X = pd.DataFrame(
        {
            "feature": [
                0.1,
                0.9,
            ]
        }
    )

    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        runner._positive_probability(
            NoProbabilityClassifier(),
            X,
        )