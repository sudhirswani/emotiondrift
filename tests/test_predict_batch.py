from src.feature_engineering.emotion_extractor import EmotionExtractor

extractor = EmotionExtractor()

texts = [
    "I am happy.",
    "I am sad.",
    "I love programming.",
    "This is amazing!",
    "I am afraid.",
] * 100

predictions = extractor.predict_batch(texts)

print(len(predictions))
print(predictions[0].dominant_emotion)