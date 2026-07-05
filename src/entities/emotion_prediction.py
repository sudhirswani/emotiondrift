from dataclasses import dataclass, field
from typing import Dict, List

from src.entities.emotion_score import EmotionScore


@dataclass(slots=True)
class EmotionPrediction:
    """
    Emotion prediction for one text.
    """

    text: str

    probabilities: Dict[str, float]

    dominant_emotion: str

    top_emotions: List[EmotionScore]

    metadata: Dict = field(default_factory=dict)

    def probability(self, emotion: str) -> float:
        return self.probabilities.get(emotion, 0.0)

    def top(self, n: int = 3) -> List[EmotionScore]:
        return self.top_emotions[:n]

    def as_dict(self):
        return {
            "text": self.text,
            "dominant_emotion": self.dominant_emotion,
            "probabilities": self.probabilities,
            "top_emotions": [
                {
                    "emotion": s.emotion,
                    "probability": s.probability,
                }
                for s in self.top_emotions
            ],
            "metadata": self.metadata,
        }