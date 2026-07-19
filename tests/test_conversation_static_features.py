import pandas as pd

from src.feature_engineering.conversation_feature_engineer import (
    ConversationFeatureEngineer,
)


def make_engineer() -> ConversationFeatureEngineer:
    engineer = ConversationFeatureEngineer.__new__(
        ConversationFeatureEngineer
    )

    engineer.coping_words = {
        "calm",
        "accept",
    }

    engineer.distress_words = {
        "angry",
        "frustrated",
    }

    return engineer


def test_final_customer_turn_features_are_generated():
    engineer = make_engineer()

    df = pd.DataFrame(
        {
            "conversation_id": ["c1", "c1", "c1"],
            "turn": [1, 3, 5],
            "speaker": [
                "customer",
                "customer",
                "customer",
            ],
            "text": [
                "I need some help.",
                "This is frustrating.",
                "I am very angry now.",
            ],
            "dataset": ["test"] * 3,
            "split": ["train"] * 3,
            "dominant_emotion": [
                "neutral",
                "annoyance",
                "anger",
            ],
            "emotion_drift": [0.0, 0.4, 0.8],
            "emotion_changed": [False, True, True],
            "intensity_score": [0.0, -1.0, -2.0],
            "anger": [0.05, 0.30, 0.85],
            "joy": [0.10, 0.05, 0.01],
            "neutral": [0.80, 0.40, 0.05],
        }
    )

    result = engineer.generate(df)

    assert len(result) == 1

    row = result.iloc[0]

    assert row["final_intensity_score"] == -2.0
    assert row["final_emotion_anger"] == 0.85
    assert row["final_emotion_joy"] == 0.01
    assert row["final_emotion_neutral"] == 0.05


def test_final_turn_is_selected_by_turn_order():
    engineer = make_engineer()

    df = pd.DataFrame(
        {
            "conversation_id": ["c1", "c1"],
            "turn": [8, 2],
            "speaker": ["customer", "customer"],
            "text": ["Final message", "Earlier message"],
            "dataset": ["test", "test"],
            "split": ["train", "train"],
            "dominant_emotion": ["anger", "neutral"],
            "emotion_drift": [0.7, 0.0],
            "emotion_changed": [True, False],
            "intensity_score": [-2.0, 0.0],
            "anger": [0.90, 0.05],
            "neutral": [0.05, 0.90],
        }
    )

    result = engineer.generate(df)

    row = result.iloc[0]

    assert row["final_emotion_anger"] == 0.90
    assert row["final_intensity_score"] == -2.0