from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class EmotionScore:
    """
    Represents the probability of one emotion.
    """

    emotion: str
    probability: float

    def __str__(self) -> str:
        return f"{self.emotion}: {self.probability:.4f}"