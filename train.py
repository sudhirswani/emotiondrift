from src.pipelines.emotion_extraction_pipeline import EmotionExtractionPipeline
from src.pipelines.timeline_pipeline import TimelinePipeline
from src.pipelines.feature_engineering_pipeline import FeatureEngineeringPipeline
from src.pipelines.label_pipeline import LabelPipeline
from src.pipelines.training_pipeline import TrainingPipeline


def main():

    EmotionExtractionPipeline().run()

    TimelinePipeline().run()

    FeatureEngineeringPipeline().run()

    LabelPipeline().run()

    TrainingPipeline().run()


if __name__ == "__main__":
    main()