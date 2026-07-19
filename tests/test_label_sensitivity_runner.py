from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.analysis.label_sensitivity_runner import (
    LabelSensitivityRunner,
)


def make_feature_dataframe(
    rows: int = 40,
) -> pd.DataFrame:
    """
    Create conversation-level features suitable for all four
    sensitivity scenarios.
    """

    index = np.arange(rows)

    return pd.DataFrame(
        {
            "conversation_id": [
                f"conversation_{value}"
                for value in index
            ],
            "turn_count": 5 + index % 8,
            "customer_turn_count": 3 + index % 5,
            "agent_turn_count": 2 + index % 4,
            "drift_score": np.linspace(
                0.20,
                0.85,
                rows,
            ),
            "max_drift": np.linspace(
                0.25,
                0.95,
                rows,
            ),
            "drift_variance": np.linspace(
                0.05,
                0.40,
                rows,
            ),
            "emotion_change_rate": np.linspace(
                0.10,
                0.80,
                rows,
            ),
            "flow_variability": np.linspace(
                0.70,
                2.10,
                rows,
            ),
            "mean_intensity": np.linspace(
                0.20,
                0.75,
                rows,
            ),
            "max_intensity": np.linspace(
                0.30,
                0.95,
                rows,
            ),
            "intensity_variance": np.linspace(
                0.05,
                0.35,
                rows,
            ),
            "customer_mean_drift": np.linspace(
                0.15,
                0.80,
                rows,
            ),
            "coping_count": [
                value % 4
                for value in index
            ],
            "distress_count": [
                value % 6
                for value in index
            ],
            "final_emotion_anger": np.linspace(
                0.05,
                0.70,
                rows,
            ),
            "final_emotion_neutral": np.linspace(
                0.80,
                0.10,
                rows,
            ),
        }
    )


def write_feature_dataset(
    tmp_path: Path,
    dataset_key: str = "abcd",
) -> Path:
    path = (
        tmp_path
        / f"{dataset_key}_conversation_features.parquet"
    )

    make_feature_dataframe().to_parquet(
        path,
        index=False,
    )

    return path


def make_scenarios() -> dict:
    return {
        "conservative": {
            "display_name": "Conservative",
            "drift_threshold": 0.60,
            "flow_variability_threshold": 1.75,
            "coping_threshold": 2,
            "distress_threshold": 4,
        },
        "baseline": {
            "display_name": "Baseline",
            "drift_threshold": 0.50,
            "flow_variability_threshold": 1.50,
            "coping_threshold": 2,
            "distress_threshold": 3,
        },
        "moderate": {
            "display_name": "Moderate",
            "drift_threshold": 0.40,
            "flow_variability_threshold": 1.25,
            "coping_threshold": 2,
            "distress_threshold": 2,
        },
        "liberal": {
            "display_name": "Liberal",
            "drift_threshold": 0.30,
            "flow_variability_threshold": 1.00,
            "coping_threshold": 1,
            "distress_threshold": 2,
        },
    }


def build_runner(
    monkeypatch,
    tmp_path: Path,
) -> LabelSensitivityRunner:
    """
    Construct a runner without depending on the real config file.
    """

    feature_path = write_feature_dataset(
        tmp_path,
        "abcd",
    )

    monkeypatch.setattr(
        LabelSensitivityRunner,
        "_validate_configuration",
        lambda self: None,
    )

    runner = LabelSensitivityRunner()

    runner.scenarios = make_scenarios()

    runner.scenarios["conservative"] = {
        "display_name": "Conservative",
        "drift_threshold": 0.55,
        "flow_variability_threshold": 1.50,
        "coping_threshold": 3,
        "distress_threshold": 3,
    }

    runner.dataset_settings = {
        "abcd": {
            "enabled": True,
            "display_name": "ABCD",
            "features_path": feature_path,
        }
    }

    runner.feature_set = "combined"
    runner.model_name = "Random Forest"
    runner.n_splits = 3
    runner.n_repeats = 2
    runner.random_state = 42
    runner.minimum_positive_samples = 3

    runner.output_directory = (
        tmp_path
        / "label_sensitivity"
    )

    return runner


def make_validation_runner() -> LabelSensitivityRunner:
    runner = LabelSensitivityRunner.__new__(
        LabelSensitivityRunner
    )

    runner.scenarios = make_scenarios()

    runner.dataset_settings = {
        "abcd": {
            "enabled": True,
            "display_name": "ABCD",
            "features_path": "abcd.parquet",
        }
    }

    runner.feature_set = "combined"
    runner.model_name = "Random Forest"
    runner.n_splits = 3
    runner.n_repeats = 2
    runner.random_state = 42
    runner.minimum_positive_samples = 3

    return runner


def test_validate_configuration_accepts_valid_settings():
    runner = make_validation_runner()

    runner._validate_configuration()


def test_rejects_missing_scenarios():
    runner = make_validation_runner()
    runner.scenarios = {}

    with pytest.raises(
        ValueError,
        match="No label-sensitivity scenarios",
    ):
        runner._validate_configuration()


def test_rejects_scenario_missing_threshold():
    runner = make_validation_runner()

    del runner.scenarios[
        "baseline"
    ]["distress_threshold"]

    with pytest.raises(
        ValueError,
        match="missing fields",
    ):
        runner._validate_configuration()


def test_rejects_negative_scenario_threshold():
    runner = make_validation_runner()

    runner.scenarios[
        "baseline"
    ]["drift_threshold"] = -0.10

    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        runner._validate_configuration()


def test_rejects_invalid_cross_validation_folds():
    runner = make_validation_runner()
    runner.n_splits = 1

    with pytest.raises(
        ValueError,
        match="n_splits",
    ):
        runner._validate_configuration()


def test_rejects_invalid_repeat_count():
    runner = make_validation_runner()
    runner.n_repeats = 0

    with pytest.raises(
        ValueError,
        match="n_repeats",
    ):
        runner._validate_configuration()


def test_dataset_path_exists(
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
    assert path.name == (
        "abcd_conversation_features.parquet"
    )


def test_missing_dataset_path_is_rejected(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.dataset_settings[
        "abcd"
    ]["features_path"] = (
        tmp_path / "missing.parquet"
    )

    with pytest.raises(
        FileNotFoundError,
        match="Conversation feature file was not found",
    ):
        runner._dataset_path(
            "abcd"
        )


def test_load_features(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    features = runner.load_features(
        "abcd"
    )

    assert len(features) == 40
    assert "drift_score" in features.columns
    assert "flow_variability" in features.columns
    assert "intervention_worthy" not in (
        features.columns
    )


def test_generate_labels_uses_existing_generator(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    features = runner.load_features(
        "abcd"
    )

    labeled = runner.generate_labels(
        feature_df=features,
        scenario_key="baseline",
        scenario=runner.scenarios[
            "baseline"
        ],
    )

    assert (
        "intervention_worthy"
        in labeled.columns
    )

    assert set(
        labeled[
            "intervention_worthy"
        ].unique()
    ).issubset(
        {
            0,
            1,
        }
    )


def test_liberal_scenario_produces_at_least_baseline_positives(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    features = runner.load_features(
        "abcd"
    )

    baseline = runner.generate_labels(
        feature_df=features,
        scenario_key="baseline",
        scenario=runner.scenarios[
            "baseline"
        ],
    )

    liberal = runner.generate_labels(
        feature_df=features,
        scenario_key="liberal",
        scenario=runner.scenarios[
            "liberal"
        ],
    )

    assert int(
        liberal[
            "intervention_worthy"
        ].sum()
    ) >= int(
        baseline[
            "intervention_worthy"
        ].sum()
    )


def test_class_distribution(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    features = runner.load_features(
        "abcd"
    )

    labeled = runner.generate_labels(
        feature_df=features,
        scenario_key="baseline",
        scenario=runner.scenarios[
            "baseline"
        ],
    )

    distribution = (
        runner.class_distribution(
            labeled
        )
    )

    assert distribution[
        "total_samples"
    ] == 40

    assert (
        distribution[
            "positive_samples"
        ]
        + distribution[
            "negative_samples"
        ]
        == 40
    )

    assert (
        0.0
        <= distribution[
            "positive_rate"
        ]
        <= 1.0
    )


def test_select_feature_columns_combined(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    labeled = runner.generate_labels(
        feature_df=runner.load_features(
            "abcd"
        ),
        scenario_key="baseline",
        scenario=runner.scenarios[
            "baseline"
        ],
    )

    X, y = runner.prepare_features(
        labeled
    )

    assert (
        "intervention_worthy"
        not in X.columns
    )

    assert (
        "conversation_id"
        not in X.columns
    )

    assert "drift_score" in X.columns
    assert "distress_count" in X.columns
    assert len(y) == len(X)


def test_build_model_returns_random_forest(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    model = runner.build_model()

    assert isinstance(
        model,
        RandomForestClassifier,
    )


def test_validate_scenario_eligibility_accepts_trainable_labels(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    y = pd.Series(
        [0] * 20 + [1] * 6
    )

    runner.validate_scenario_eligibility(
        y
    )


def test_validate_scenario_eligibility_rejects_single_class(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    y = pd.Series(
        [0] * 20
    )

    with pytest.raises(
        ValueError,
        match="both target classes",
    ):
        runner.validate_scenario_eligibility(
            y
        )


def test_validate_scenario_eligibility_rejects_too_few_positives(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.minimum_positive_samples = 4

    y = pd.Series(
        [0] * 20 + [1] * 2
    )

    with pytest.raises(
        ValueError,
        match="positive samples",
    ):
        runner.validate_scenario_eligibility(
            y
        )


def test_validate_scenario_eligibility_rejects_more_folds_than_minority(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.n_splits = 5

    y = pd.Series(
        [0] * 20 + [1] * 4
    )

    with pytest.raises(
        ValueError,
        match="minority-class",
    ):
        runner.validate_scenario_eligibility(
            y
        )


def test_run_cross_validation_returns_fold_and_summary_rows(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    labeled = runner.generate_labels(
        feature_df=runner.load_features(
            "abcd"
        ),
        scenario_key="liberal",
        scenario=runner.scenarios[
            "liberal"
        ],
    )

    X, y = runner.prepare_features(
        labeled
    )

    runner.minimum_positive_samples = 1

    fold_results, summary = (
        runner.run_cross_validation(
            X=X,
            y=y,
            dataset_key="abcd",
            dataset_name="ABCD",
            scenario_key="liberal",
            scenario_name="Liberal",
        )
    )

    assert len(fold_results) == (
        runner.n_splits
        * runner.n_repeats
    )

    assert not summary.empty

    assert {
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    }.issubset(
        set(summary["metric"])
    )


def test_run_dataset_returns_distribution_and_cv_results(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.n_splits = 2
    runner.minimum_positive_samples = 1

    result = runner.run_dataset(
        dataset_key="abcd"
    )

    assert len(
        result["distributions"]
    ) == 4

    assert not result[
        "fold_results"
    ].empty

    assert not result[
        "summary_results"
    ].empty


def test_save_results_generates_three_csv_files(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    distributions = pd.DataFrame(
        [
            {
                "dataset_key": "abcd",
                "scenario_key": "baseline",
                "total_samples": 40,
                "positive_samples": 5,
                "negative_samples": 35,
                "positive_rate": 0.125,
            }
        ]
    )

    fold_results = pd.DataFrame(
        [
            {
                "dataset_key": "abcd",
                "scenario_key": "baseline",
                "fold": 1,
                "f1": 0.25,
            }
        ]
    )

    summary_results = pd.DataFrame(
        [
            {
                "dataset_key": "abcd",
                "scenario_key": "baseline",
                "metric": "f1",
                "mean": 0.25,
                "std": 0.05,
            }
        ]
    )

    outputs = runner.save_results(
        distributions=distributions,
        fold_results=fold_results,
        summary_results=summary_results,
    )

    assert set(outputs) == {
        "label_distribution",
        "fold_results",
        "summary_results",
    }

    for path in outputs.values():
        assert path.exists()


def test_run_combines_enabled_datasets(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.n_splits = 2
    runner.minimum_positive_samples = 1

    result, outputs = runner.run()

    assert not result[
        "distributions"
    ].empty

    assert not result[
        "fold_results"
    ].empty

    assert not result[
        "summary_results"
    ].empty

    for path in outputs.values():
        assert path.exists()


def test_run_does_not_overwrite_source_feature_file(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.n_splits = 2
    runner.minimum_positive_samples = 1

    source_path = runner._dataset_path(
        "abcd"
    )

    before = source_path.read_bytes()

    runner.run()

    after = source_path.read_bytes()

    assert before == after

def test_run_dataset_skips_ineligible_scenario(
    monkeypatch,
    tmp_path,
):
    runner = build_runner(
        monkeypatch,
        tmp_path,
    )

    runner.scenarios = {
        "too_strict": {
            "display_name": "Too Strict",
            "drift_threshold": 0.80,
            "flow_variability_threshold": 2.00,
            "coping_threshold": 0,
            "distress_threshold": 5,
        },
        "liberal": runner.scenarios[
            "liberal"
        ],
    }

    runner.minimum_positive_samples = 3
    runner.n_splits = 3

    result = runner.run_dataset(
        dataset_key="abcd"
    )

    distributions = result[
        "distributions"
    ]

    strict_row = distributions[
        distributions["scenario_key"]
        == "too_strict"
    ].iloc[0]

    assert strict_row["cv_status"] == (
        "skipped"
    )

    assert (
        "positive samples"
        in strict_row["cv_skip_reason"]
        or "both target classes"
        in strict_row["cv_skip_reason"]
        or "minority-class"
        in strict_row["cv_skip_reason"]
    )

    liberal_row = distributions[
        distributions["scenario_key"]
        == "liberal"
    ].iloc[0]

    assert liberal_row["cv_status"] == (
        "completed"
    )

    assert not result[
        "fold_results"
    ].empty