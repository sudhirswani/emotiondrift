import pandas as pd

from src.feature_engineering.emotion_extractor import EmotionExtractor


class EmotionPredictionTransformer:
    """
    Adds emotion prediction columns to a dataframe.

    Required input column:
        text_column, default: text

    Output:
        dominant_emotion
        <one column per emotion label>
    """

    def __init__(self, text_column: str = "text"):
        self.text_column = text_column
        self.extractor = EmotionExtractor()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:

        if self.text_column not in df.columns:
            raise ValueError(f"'{self.text_column}' column not found.")

        df = df.copy()

        predictions = self.extractor.predict_batch(
            df[self.text_column].astype(str).tolist()
        )

        if len(predictions) != len(df):
            raise RuntimeError(
                "Number of predictions does not match dataframe rows."
            )

        df["dominant_emotion"] = [
            p.dominant_emotion
            for p in predictions
        ]

        if not predictions:
            return df

        emotion_labels = sorted(
            predictions[0].probabilities.keys()
        )

        for emotion in emotion_labels:
            df[emotion] = [
                p.probabilities[emotion]
                for p in predictions
            ]

        return df
