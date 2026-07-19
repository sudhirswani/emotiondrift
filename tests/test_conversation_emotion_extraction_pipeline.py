import pandas as pd

from src.pipelines.conversation_emotion_extraction_pipeline import (
    ConversationEmotionExtractionPipeline,
)


def test_select_customer_turns_returns_only_customers():
    pipeline = ConversationEmotionExtractionPipeline.__new__(
        ConversationEmotionExtractionPipeline
    )

    df = pd.DataFrame(
        {
            "conversation_id": ["c1", "c1", "c1", "c1"],
            "turn": [0, 1, 2, 3],
            "speaker": [
                "agent",
                "customer",
                "agent",
                "CUSTOMER",
            ],
            "text": [
                "Hello, how can I help?",
                "My order has not arrived.",
                "Let me check that.",
                "I am becoming frustrated.",
            ],
            "dataset": ["test"] * 4,
            "split": ["train"] * 4,
        }
    )

    result = pipeline.select_customer_turns(df)

    assert len(result) == 2

    assert (
        result["speaker"]
        .str.lower()
        .eq("customer")
        .all()
    )

    assert result["turn"].tolist() == [1, 3]


def test_select_customer_turns_preserves_columns():
    pipeline = ConversationEmotionExtractionPipeline.__new__(
        ConversationEmotionExtractionPipeline
    )

    df = pd.DataFrame(
        {
            "conversation_id": ["c1"],
            "turn": [4],
            "speaker": ["customer"],
            "text": ["This is taking too long."],
            "dataset": ["test"],
            "split": ["train"],
            "clean_text": ["this is taking too long"],
        }
    )

    result = pipeline.select_customer_turns(df)

    assert result.columns.tolist() == df.columns.tolist()
    assert result.iloc[0]["conversation_id"] == "c1"
    assert result.iloc[0]["turn"] == 4


def test_select_customer_turns_rejects_missing_speaker():
    pipeline = ConversationEmotionExtractionPipeline.__new__(
        ConversationEmotionExtractionPipeline
    )

    df = pd.DataFrame(
        {
            "conversation_id": ["c1"],
            "turn": [0],
            "text": ["Example"],
        }
    )

    try:
        pipeline.select_customer_turns(df)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "speaker" in str(error)


def test_select_customer_turns_rejects_no_customers():
    pipeline = ConversationEmotionExtractionPipeline.__new__(
        ConversationEmotionExtractionPipeline
    )

    df = pd.DataFrame(
        {
            "conversation_id": ["c1", "c1"],
            "turn": [0, 1],
            "speaker": ["agent", "agent"],
            "text": ["Hello", "Can I help?"],
        }
    )

    try:
        pipeline.select_customer_turns(df)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert "No customer utterances" in str(error)