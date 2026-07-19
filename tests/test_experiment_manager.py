import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import pytest
from src.experiments.experiment_manager import (
    ExperimentManager,
)


def make_manager() -> ExperimentManager:
    manager = ExperimentManager.__new__(
        ExperimentManager
    )

    manager.feature_sets = [
        "static",
        "temporal",
    ]

    manager.datasets = {
        "abcd": {
            "enabled": True,
            "path": (
                "data/processed/"
                "abcd_training_dataset.parquet"
            ),
            "display_name": "ABCD",
        },
        "disabled_dataset": {
            "enabled": False,
            "path": "unused.parquet",
            "display_name": "Disabled",
        },
    }

    return manager


def test_enabled_datasets_excludes_disabled_entries():
    manager = make_manager()

    result = manager._enabled_datasets()

    assert len(result) == 1
    assert result[0][0] == "abcd"


def test_safe_name():
    assert (
        ExperimentManager._safe_name(
            "Taskmaster TM1-TM4"
        )
        == "taskmaster_tm1_tm4"
    )


def test_distribution_count_supports_string_keys():
    distribution = {
        "0": 98,
        "1": 2,
    }

    assert (
        ExperimentManager._distribution_count(
            distribution,
            0,
        )
        == 98
    )

    assert (
        ExperimentManager._distribution_count(
            distribution,
            1,
        )
        == 2
    )


def test_distribution_count_supports_integer_keys():
    distribution = {
        0: 90,
        1: 10,
    }

    assert (
        ExperimentManager._distribution_count(
            distribution,
            0,
        )
        == 90
    )

    assert (
        ExperimentManager._distribution_count(
            distribution,
            1,
        )
        == 10
    )


def test_resolve_dataset_path_returns_absolute_path():
    result = ExperimentManager._resolve_dataset_path(
        "data/example.parquet"
    )

    assert isinstance(result, Path)
    assert result.is_absolute()
    assert result.name == "example.parquet"

def test_cross_validation_model_mapping():
    assert (
        ExperimentManager.MODEL_CONFIG_NAMES[
            "Logistic Regression"
        ]
        == "logistic_regression"
    )

    assert (
        ExperimentManager.MODEL_CONFIG_NAMES[
            "Random Forest"
        ]
        == "random_forest"
    )

def test_run_cross_validation_rejects_missing_payload(
    monkeypatch,
):
    manager = make_manager()

    monkeypatch.setattr(
        manager,
        "_cross_validation_enabled",
        lambda: True,
    )

    with pytest.raises(
        ValueError,
        match="missing models, features, or target",
    ):
        manager._run_cross_validation(
            training_result={},
            dataset_name="Test",
            feature_set="temporal",
        )

def test_archive_models_rejects_missing_payload(
    monkeypatch,
):
    manager = make_manager()

    monkeypatch.setattr(
        "src.experiments.experiment_manager.Config.get",
        lambda key, default=None: (
            True
            if key == "experiments.save_models"
            else default
        ),
    )

    with pytest.raises(
        ValueError,
        match="missing models, features, or target",
    ):
        manager._archive_models(
            training_result={},
            dataset_key="abcd",
            dataset_name="ABCD",
            feature_set="temporal",
        )

def test_archive_models_skips_when_disabled(
    monkeypatch,
):
    manager = make_manager()

    monkeypatch.setattr(
        "src.experiments.experiment_manager.Config.get",
        lambda key, default=None: (
            False
            if key == "experiments.save_models"
            else default
        ),
    )

    manager._archive_models(
        training_result={},
        dataset_key="abcd",
        dataset_name="ABCD",
        feature_set="temporal",
    )