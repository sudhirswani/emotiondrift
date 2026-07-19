from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

import torch
from src.utils.pipeline_control import PipelineControl
from src.utils.logger import Logger
from src.utils.config import Config
from src.entities.emotion_prediction import EmotionPrediction
from src.entities.emotion_score import EmotionScore
from typing import List
from tqdm import tqdm
import time

logger = Logger.get_logger(__name__)

class EmotionExtractor:

    def __init__(self):

        self.config = Config.load()

        emotion_cfg = self.config.get("emotion_model", {})

        self.model_name = emotion_cfg.get(
            "model_name",
            "SamLowe/roberta-base-go_emotions"
        )

        self.max_length = emotion_cfg.get(
            "max_length",
            128
        )

        self.batch_size = emotion_cfg.get(
            "batch_size",
            32
        )

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        logger.info(f"Model      : {self.model_name}")
        logger.info(f"Batch Size : {self.batch_size}")
        logger.info(f"Max Length : {self.max_length}")

        logger.info(f"Using device: {self.device}")

        logger.info("Loading tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        logger.info("Loading model...")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)

        self.model.eval()

        self.labels = self.model.config.id2label

        logger.info("Emotion model loaded successfully.")


    def predict(self, text: str) -> EmotionPrediction:
        return self._predict_batch([text])[0]
    
    def _predict_batch(self, texts: List[str]) -> List[EmotionPrediction]:
        """
        Predict emotions for a batch of texts.

        Parameters
        ----------
        texts : List[str]

        Returns
        -------
        List[EmotionPrediction]
        """

        if not texts:
            return []

        # Tokenize the whole batch
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = torch.sigmoid(outputs.logits).cpu().numpy()

        predictions = []

        for text, probs in zip(texts, probabilities):

            emotion_probs = {
                self.labels[i]: float(probs[i])
                for i in range(len(probs))
            }

            top3 = sorted(
                emotion_probs.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:3]

            top3_scores = [
                EmotionScore(
                    emotion=e,
                    probability=p
                )
                for e, p in top3
            ]

            prediction = EmotionPrediction(
                text=text,
                probabilities=emotion_probs,
                dominant_emotion=top3_scores[0].emotion,
                top_emotions=top3_scores,
            )

            predictions.append(prediction)

        return predictions
    
    def predict_batch(
        self,
        texts: List[str],
    ) -> List[EmotionPrediction]:
        """
        Predict emotions for a large collection of texts.

        The stop flag is checked before every batch. If it exists,
        processing stops after the previous batch completed.
        """

        if not texts:
            return []

        logger.info(
            "Processing %d texts...",
            len(texts),
        )

        start = time.perf_counter()
        predictions: List[EmotionPrediction] = []

        total_batches = (
            len(texts) + self.batch_size - 1
        ) // self.batch_size

        for batch_number, i in enumerate(
            tqdm(
                range(
                    0,
                    len(texts),
                    self.batch_size,
                ),
                desc="Emotion Extraction",
            ),
            start=1,
        ):
            PipelineControl.check_stop(
                "emotion extraction before "
                f"batch {batch_number}/{total_batches}"
            )

            batch = texts[
                i:i + self.batch_size
            ]

            batch_predictions = self._predict_batch(
                batch
            )

            predictions.extend(
                batch_predictions
            )

        elapsed = time.perf_counter() - start

        logger.info(
            "Finished emotion extraction in %.2f sec",
            elapsed,
        )

        if elapsed > 0:
            logger.info(
                "Average speed = %.2f texts/sec",
                len(texts) / elapsed,
            )

        return predictions