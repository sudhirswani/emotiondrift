from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.evaluation.cross_dataset_runner import (
    CrossDatasetRunner,
)
from src.experiments.model_archive import (
    ExperimentModelArchive,
)


def make_dataset(
    negative_count: int = 20,
    positive_count: int = 5,
) -> pd.DataFrame:
    """
    Create a small compatible binary target dataset.
    """

    return pd.DataFrame(
        {
            "drift_score": np.concatenate(
                [
                    np.linspace(
                        0.05,
                        0.40,
                        negative_count,
                    ),
                    np.linspace(
                        0.55,
                        0.95,
                        positive_count,
                    ),
                ]
            ),
            "flow_variability": np.concatenate(
                [
                    np.linspace(
                        0.10,
                        0.80,
                        negative_count,
                    ),
                    np.linspace(
                        1.00,
                        1.80,
                        positive_count,
                    ),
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


def create_test_environment(
    tmp_path: Path,
) -> tuple[
    ExperimentModelArchive,
    Path,
    Path,
]:
    """
    Create:

    - a source model archive;
    - a target parquet dataset;
    - a source-optimized threshold file.
    """

    source_dataframe = make_dataset(
        negative_count=20,
        positive_count=5,
    )

    target_dataframe = make_dataset(
        negative_count=24,
        positive_count=6,
    )

    archive_directory = (
        tmp_path
        / "models"
    )

    archive = ExperimentModelArchive(
        output_directory=archive_directory
    )

    archive.save(
        model=make_fitted_model(
            source_dataframe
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
            source_dataframe
        ),
        positive_samples=int(
            source_dataframe[
                "intervention_worthy"
            ].sum()
        ),
        negative_samples=int(
            (
                source_dataframe[
                    "intervention_worthy"
                ]
                == 0
            ).sum()
        ),
    )

    target_path = (
        tmp_path
        / "multiwoz24_training_dataset.parquet"
    )

    target_dataframe.to_parquet(
        target_path,
        index=False,
    )

    threshold_directory = (
        tmp_path
        / "thresholds"
    )

    threshold_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold_path = (
        threshold_directory
        / (
            "abcd_temporal_"
            "logistic_regression_"
            "selected_threshold.csv"
        )
    )

    pd.DataFrame(
        [
            {
                "threshold": 0.25,
            }
        ]
    ).to_csv(
        threshold_path,
        index=False,
    )

    return (
        archive,
        target_path,
        threshold_directory,
    )


def build_runner(
    monkeypatch,
    tmp_path: Path,
    threshold_mode: str = "both",
) -> CrossDatasetRunner:
    archive, target_path, threshold_directory = (
        create_test_environment(
            tmp_path
        )
    )

    monkeypatch.setattr(
        CrossDatasetRunner,
        "_validate_configuration",
        lambda self: None,
    )

    runner = CrossDatasetRunner()

    runner.selected_experiments = [
        {
            "source_dataset": "abcd",
            "target_dataset": "multiwoz24",
            "feature_set": "temporal",
            "model_name": "Logistic Regression",
        }
    ]

    runner.dataset_settings = {
        "abcd": {
            "display_name": "ABCD",
            "path": (
                tmp_path
                / "unused_abcd.parquet"
            ),
        },
        "multiwoz24": {
            "display_name": "MultiWOZ 2.4",
            "path": target_path,
        },
    }

    runner.threshold_mode = threshold_mode
    runner.default_threshold = 0.50

    runner.threshold_directory = (
        threshold_directory
    )

    runner.output_directory = (
        tmp_path
        / "cross_dataset_reports"
    )

    runner.results_filename = (
        "cross_dataset_results.csv"
    )

    runner.model_archive = archive

    return runner


def make_validation_runner(
    experiments: list[dict],
    threshold_mode: str = "both",
) -> CrossDatasetRunner:
    """
    Create a runner without invoking configuration loading.
    """

    runner = CrossDatasetRunner.__new__(
        CrossDatasetRunner
    )

    runner.selected_experiments = experiments

    runner.dataset_settings = {
        "abcd": {
            "display_name": "ABCD",
            "path": "abcd.parquet",
        },
        "multiwoz24": {
            "display_name": "MultiWOZ 2.4",
            "path": "multiwoz.parquet",
        },
        "taskmaster": {
            "display_name": "Taskmaster TM1-TM4",
            "path": "taskmaster.parquet",
        },
    }

    runner.threshold_mode = threshold_mode
    runner.default_threshold = 0.50

    return runner


def test_same_source_and_target_are_rejected():
    runner = make_validation_runner(
        [
            {
                "source_dataset": "abcd",
                "target_dataset": "abcd",
                "feature_set": "temporal",
                "model_name": "Random Forest",
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match="different source and target",
    ):
        runner._validate_configuration()


def test_duplicate_experiments_are_rejected():
    experiment = {
        "source_dataset": "abcd",
        "target_dataset": "taskmaster",
        "feature_set": "temporal",
        "model_name": "Random Forest",
    }

    runner = make_validation_runner(
        [
            experiment,
            experiment.copy(),
        ]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate cross-dataset experiment",
    ):
        runner._validate_configuration()


def test_unknown_source_dataset_is_rejected():
    runner = make_validation_runner(
        [
            {
                "source_dataset": "unknown",
                "target_dataset": "abcd",
                "feature_set": "temporal",
                "model_name": "Random Forest",
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match="Unknown source dataset",
    ):
        runner._validate_configuration()


def test_unknown_target_dataset_is_rejected():
    runner = make_validation_runner(
        [
            {
                "source_dataset": "abcd",
                "target_dataset": "unknown",
                "feature_set": "temporal",
                "model_name": "Random Forest",
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match="Unknown target dataset",
    ):
        runner._validate_configuration()


def test_invalid_threshold_mode_is_rejected():
    runner = make_validation_runner(
        [
            {
                "source_dataset": "abcd",
                "target_dataset": "taskmaster",
                "feature_set": "temporal",
                "model_name": "Random Forest",
            }
        ],
        threshold_mode="invalid",
    )

    with pytest.raises(
        ValueError,
        match="Unsupported cross-dataset threshold_mode",
    ):
        runner._validate_configuration()


def test_dataset_path_resolution(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    dataset_path = runner._dataset_path(
        "multiwoz24"
    )

    assert dataset_path.exists()

    assert dataset_path.name == (
        "multiwoz24_training_dataset.parquet"
    )


def test_missing_dataset_file_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.dataset_settings[
        "multiwoz24"
    ]["path"] = (
        tmp_path
        / "missing.parquet"
    )

    with pytest.raises(
        FileNotFoundError,
        match="target file was not found",
    ):
        runner._dataset_path(
            "multiwoz24"
        )


def test_load_target_data_uses_source_feature_schema(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = (
        runner.model_archive.load_metadata(
            dataset_key="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    X_target, y_target = (
        runner._load_target_data(
            target_dataset="multiwoz24",
            metadata=metadata,
        )
    )

    assert X_target.columns.tolist() == [
        "drift_score",
        "flow_variability",
    ]

    assert len(X_target) == 30
    assert len(y_target) == 30

    assert int(
        (y_target == 1).sum()
    ) == 6


def test_missing_target_column_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    invalid_path = (
        tmp_path
        / "missing_target.parquet"
    )

    pd.DataFrame(
        {
            "drift_score": [
                0.1,
                0.9,
            ],
            "flow_variability": [
                0.2,
                1.4,
            ],
        }
    ).to_parquet(
        invalid_path,
        index=False,
    )

    runner.dataset_settings[
        "multiwoz24"
    ]["path"] = invalid_path

    metadata = (
        runner.model_archive.load_metadata(
            dataset_key="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    with pytest.raises(
        ValueError,
        match="Target column",
    ):
        runner._load_target_data(
            target_dataset="multiwoz24",
            metadata=metadata,
        )


def test_missing_source_model_feature_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    metadata = (
        runner.model_archive.load_metadata(
            dataset_key="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    metadata["feature_columns"] = [
        "drift_score",
        "missing_feature",
    ]

    with pytest.raises(
        ValueError,
        match="does not contain all source-model features",
    ):
        runner._load_target_data(
            target_dataset="multiwoz24",
            metadata=metadata,
        )


def test_positive_probability_returns_positive_class_scores(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    class ProbabilityModel:
        classes_ = np.array(
            [
                0,
                1,
            ]
        )

        def predict_proba(
            self,
            X,
        ):
            return np.array(
                [
                    [
                        0.90,
                        0.10,
                    ],
                    [
                        0.20,
                        0.80,
                    ],
                ]
            )

    X = pd.DataFrame(
        {
            "feature": [
                0.1,
                0.9,
            ]
        }
    )

    scores = runner._positive_probability(
        ProbabilityModel(),
        X,
    )

    assert scores.tolist() == (
        pytest.approx(
            [
                0.10,
                0.80,
            ]
        )
    )

    assert scores.index.tolist() == [
        0,
        1,
    ]


def test_classifier_without_predict_proba_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    class NoProbabilityModel:
        pass

    X = pd.DataFrame(
        {
            "feature": [
                0.1,
            ]
        }
    )

    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        runner._positive_probability(
            NoProbabilityModel(),
            X,
        )


@pytest.mark.parametrize(
    "invalid_probability",
    [
        -0.1,
        1.2,
        np.nan,
        np.inf,
    ],
)
def test_invalid_probabilities_are_rejected(
    monkeypatch,
    tmp_path,
    invalid_probability,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    class InvalidProbabilityModel:
        classes_ = np.array(
            [
                0,
                1,
            ]
        )

        def predict_proba(
            self,
            X,
        ):
            return np.array(
                [
                    [
                        1.0
                        - invalid_probability,
                        invalid_probability,
                    ]
                ]
            )

    X = pd.DataFrame(
        {
            "feature": [
                0.5,
            ]
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            "non-finite|between 0 and 1"
        ),
    ):
        runner._positive_probability(
            InvalidProbabilityModel(),
            X,
        )


def test_source_optimized_threshold_is_loaded(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    threshold = (
        runner._load_source_optimized_threshold(
            source_dataset="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    assert threshold == pytest.approx(
        0.25
    )


def test_missing_source_threshold_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    threshold_path = (
        runner._source_threshold_path(
            source_dataset="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    threshold_path.unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Source-optimized threshold was not found",
    ):
        runner._load_source_optimized_threshold(
            source_dataset="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )


@pytest.mark.parametrize(
    (
        "threshold_mode",
        "expected_types",
    ),
    [
        (
            "default",
            [
                "default",
            ],
        ),
        (
            "source_optimized",
            [
                "source_optimized",
            ],
        ),
        (
            "both",
            [
                "default",
                "source_optimized",
            ],
        ),
    ],
)
def test_threshold_modes_return_expected_thresholds(
    monkeypatch,
    tmp_path,
    threshold_mode,
    expected_types,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
        threshold_mode=threshold_mode,
    )

    thresholds = (
        runner._thresholds_for_experiment(
            source_dataset="abcd",
            feature_set="temporal",
            model_name="Logistic Regression",
        )
    )

    assert [
        threshold_type
        for threshold_type, _
        in thresholds
    ] == expected_types

    if threshold_mode in {
        "default",
        "both",
    }:
        assert (
            "default",
            0.50,
        ) in thresholds

    if threshold_mode in {
        "source_optimized",
        "both",
    }:
        assert (
            "source_optimized",
            0.25,
        ) in thresholds


def test_run_experiment_returns_both_threshold_rows(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
        threshold_mode="both",
    )

    result = runner.run_experiment(
        source_dataset="abcd",
        target_dataset="multiwoz24",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    assert len(result) == 2

    assert set(
        result["threshold_type"]
    ) == {
        "default",
        "source_optimized",
    }

    required_metric_columns = {
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    }

    assert required_metric_columns.issubset(
        result.columns
    )

    assert (
        result["source_dataset_key"]
        == "abcd"
    ).all()

    assert (
        result["target_dataset_key"]
        == "multiwoz24"
    ).all()

    assert (
        result["test_samples"]
        == 30
    ).all()

    assert (
        result["actual_positive"]
        == 6
    ).all()


def test_ranking_metrics_do_not_change_between_thresholds(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
        threshold_mode="both",
    )

    result = runner.run_experiment(
        source_dataset="abcd",
        target_dataset="multiwoz24",
        feature_set="temporal",
        model_name="Logistic Regression",
    )

    assert result[
        "roc_auc"
    ].nunique() == 1

    assert result[
        "pr_auc"
    ].nunique() == 1


def test_save_results_creates_csv(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    results = pd.DataFrame(
        [
            {
                "source_dataset_key": "abcd",
                "target_dataset_key": (
                    "multiwoz24"
                ),
                "feature_set": "temporal",
                "model_name": (
                    "Logistic Regression"
                ),
                "threshold_type": "default",
                "threshold": 0.50,
                "f1": 0.25,
            }
        ]
    )

    output_path = runner.save_results(
        results
    )

    assert output_path.exists()

    loaded = pd.read_csv(
        output_path
    )

    assert len(loaded) == 1

    assert loaded.iloc[0][
        "source_dataset_key"
    ] == "abcd"


def test_save_results_rejects_empty_dataframe(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    with pytest.raises(
        ValueError,
        match="empty cross-dataset results",
    ):
        runner.save_results(
            pd.DataFrame()
        )


def test_run_combines_and_saves_results(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
        threshold_mode="both",
    )

    combined, output_path = runner.run()

    assert len(combined) == 2
    assert output_path.exists()

    saved = pd.read_csv(
        output_path
    )

    assert len(saved) == 2

    assert set(
        saved["threshold_type"]
    ) == {
        "default",
        "source_optimized",
    }


def test_run_sorts_combined_results(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.selected_experiments = [
        {
            "source_dataset": "abcd",
            "target_dataset": "multiwoz24",
            "feature_set": "temporal",
            "model_name": "Logistic Regression",
        },
        {
            "source_dataset": "abcd",
            "target_dataset": "multiwoz24",
            "feature_set": "combined",
            "model_name": "Logistic Regression",
        },
    ]

    def fake_run_experiment(
        source_dataset,
        target_dataset,
        feature_set,
        model_name,
    ):
        return pd.DataFrame(
            [
                {
                    "source_dataset_name": (
                        "ABCD"
                    ),
                    "target_dataset_name": (
                        "MultiWOZ 2.4"
                    ),
                    "feature_set": feature_set,
                    "model_name": model_name,
                    "threshold_type": (
                        "default"
                    ),
                    "threshold": 0.50,
                }
            ]
        )

    monkeypatch.setattr(
        runner,
        "run_experiment",
        fake_run_experiment,
    )

    combined, _ = runner.run()

    assert combined[
        "feature_set"
    ].tolist() == [
        "combined",
        "temporal",
    ]