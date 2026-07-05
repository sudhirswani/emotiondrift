from pprint import pprint

from src.feature_engineering.emotion_extractor import EmotionExtractor

extractor = EmotionExtractor()

result = extractor.predict(
    "I am extremely happy today because I got promoted!"
)

pprint(result)