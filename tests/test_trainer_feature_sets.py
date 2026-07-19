import pandas as pd
import pytest

from src.training.trainer import Trainer


@pytest.fixture
def training_df():
    return pd.DataFrame(
        {
            "timeline_id": ["t1", "t2", "t3", "t4"],
            "step_1": [1, 2, 3, 4],
            "step_2": [2, 3, 4, 5],
            "step_10": [3, 4, 5, 6],
            "drift_score": [0.1, 0.2, 0.7, 0.8],
            "flow_variability": [0.2, 0.3, 1.5, 1.8],
            "coping_count": [4, 3, 0, 1],
            "distress_count": [0, 1, 4, 5],
            "intervention_worthy": [0, 0, 1, 1],
        }
    )


def make_trainer(feature_set: str) -> Trainer:
    trainer = Trainer.__new__(Trainer)
    trainer.feature_set = feature_set
    trainer.logger = type(
        "TestLogger",
        (),
        {"info": lambda *args, **kwargs: None},
    )()
    return trainer


def test_static_feature_set_uses_final_step(training_df):
    trainer = make_trainer("static")

    columns = trainer._select_feature_columns(
        training_df
    )

    assert columns == ["step_10"]


def test_temporal_feature_set(training_df):
    trainer = make_trainer("temporal")

    columns = trainer._select_feature_columns(
        training_df
    )

    assert columns == [
        "drift_score",
        "flow_variability",
    ]


def test_lexical_feature_set(training_df):
    trainer = make_trainer("lexical")

    columns = trainer._select_feature_columns(
        training_df
    )

    assert columns == [
        "coping_count",
        "distress_count",
    ]


def test_combined_feature_set_preserves_all_numeric_features(
    training_df,
):
    trainer = make_trainer("combined")

    columns = trainer._select_feature_columns(
        training_df
    )

    assert columns == [
        "step_1",
        "step_2",
        "step_10",
        "drift_score",
        "flow_variability",
        "coping_count",
        "distress_count",
    ]


def test_prepare_features_returns_target(training_df):
    trainer = make_trainer("temporal")

    X, y = trainer.prepare_features(
        training_df
    )

    assert X.columns.tolist() == [
        "drift_score",
        "flow_variability",
    ]

    assert y.tolist() == [0, 0, 1, 1]


def test_invalid_feature_set_fails():
    trainer = make_trainer("unknown")

    df = pd.DataFrame(
        {
            "drift_score": [0.1, 0.5],
            "intervention_worthy": [0, 1],
        }
    )

    with pytest.raises(ValueError):
        trainer._select_feature_columns(df)