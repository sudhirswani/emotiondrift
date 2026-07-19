from src.pipelines.emotion_extraction_pipeline import (
    EmotionExtractionPipeline,
)
from src.pipelines.timeline_pipeline import TimelinePipeline
from src.pipelines.feature_engineering_pipeline import (
    FeatureEngineeringPipeline,
)
from src.pipelines.label_pipeline import LabelPipeline
from src.pipelines.training_pipeline import TrainingPipeline

from src.pipelines.conversation_dataset_pipeline import (
    ConversationDatasetPipeline,
)
from src.pipelines.conversation_emotion_extraction_pipeline import (
    ConversationEmotionExtractionPipeline,
)
from src.pipelines.conversation_drift_pipeline import (
    ConversationDriftPipeline,
)
from src.pipelines.conversation_feature_engineering_pipeline import (
    ConversationFeatureEngineeringPipeline,
)
from src.pipelines.conversation_label_pipeline import (
    ConversationLabelPipeline,
)
from src.pipelines.conversation_training_pipeline import (
    ConversationTrainingPipeline,
)
from src.utils.config import Config
from src.utils.logger import Logger
from src.utils.pipeline_control import (
    PipelineControl,
    PipelineStopRequested,
)
from pathlib import Path


logger = Logger.get_logger(__name__)


def run_stage(
    stage_name: str,
    pipeline,
    enabled: bool = True,
    output_path: str | None = None,
) -> None:
    PipelineControl.check_stop(
        f"before {stage_name}"
    )

    reuse_existing = bool(
        Config.get(
            "pipeline.reuse_existing_outputs",
            False,
        )
    )

    if not enabled:
        if output_path is None:
            logger.info(
                "Skipping disabled stage: %s",
                stage_name,
            )
            return

        output_file = Path(output_path)

        if output_file.exists():
            logger.info(
                "Skipping stage '%s'; using existing output: %s",
                stage_name,
                output_file,
            )
            return

        raise FileNotFoundError(
            f"Stage '{stage_name}' is disabled, but its "
            f"required output does not exist: {output_file}"
        )

    if (
        reuse_existing
        and output_path is not None
        and Path(output_path).exists()
    ):
        logger.info(
            "Reusing existing output for stage '%s': %s",
            stage_name,
            output_path,
        )
        return

    logger.info(
        "Starting pipeline stage: %s",
        stage_name,
    )

    pipeline.run()

    logger.info(
        "Completed pipeline stage: %s",
        stage_name,
    )

    PipelineControl.check_stop(
        f"after {stage_name}"
    )

def run_text_pipeline() -> None:
    """Run the original Reddit/CSV text pipeline."""

    stages = [
        (
            "Text Emotion Extraction",
            EmotionExtractionPipeline(),
        ),
        (
            "Timeline Generation",
            TimelinePipeline(),
        ),
        (
            "Feature Engineering",
            FeatureEngineeringPipeline(),
        ),
        (
            "Label Generation",
            LabelPipeline(),
        ),
        (
            "Model Training",
            TrainingPipeline(),
        ),
    ]

    for stage_name, pipeline in stages:
        run_stage(stage_name, pipeline)


def run_conversation_pipeline() -> None:
    stages = [
        (
            "Conversation Dataset Loading",
            ConversationDatasetPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.dataset_loading",
                    True,
                )
            ),
            Config.get(
                "paths.conversation_turns"
            ),
        ),
        (
            "Conversation Emotion Extraction",
            ConversationEmotionExtractionPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.emotion_extraction",
                    True,
                )
            ),
            Config.get(
                "paths.conversation_emotion_vectors"
            ),
        ),
        (
            "Conversation Drift Calculation",
            ConversationDriftPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.drift_calculation",
                    True,
                )
            ),
            Config.get(
                "paths.conversation_drift"
            ),
        ),
        (
            "Conversation Feature Engineering",
            ConversationFeatureEngineeringPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.feature_engineering",
                    True,
                )
            ),
            Config.get(
                "paths.conversation_features"
            ),
        ),
        (
            "Conversation Label Generation",
            ConversationLabelPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.label_generation",
                    True,
                )
            ),
            Config.get(
                "paths.conversation_training_dataset"
            ),
        ),
        (
            "Conversation Model Training",
            ConversationTrainingPipeline(),
            bool(
                Config.get(
                    "pipeline.stages.training",
                    True,
                )
            ),
            None,
        ),
    ]

    for (
        stage_name,
        pipeline,
        enabled,
        output_path,
    ) in stages:
        run_stage(
            stage_name=stage_name,
            pipeline=pipeline,
            enabled=enabled,
            output_path=output_path,
        )

def main() -> None:
    stop_file = PipelineControl.get_stop_file()

    if stop_file.exists():
        raise PipelineStopRequested(
            f"Cannot start because {stop_file} already exists. "
            "Delete it before starting a new run."
        )

    mode = Config.get(
        "input.mode",
        "text",
    )

    if mode == "text":
        run_text_pipeline()
        return

    if mode == "conversation":
        run_conversation_pipeline()
        return

    raise ValueError(
        "Unsupported input mode. Expected 'text' or "
        f"'conversation'. Found: {mode}"
    )


if __name__ == "__main__":
    try:
        main()

    except PipelineStopRequested as exc:
        logger.warning("=" * 60)
        logger.warning("PIPELINE STOPPED GRACEFULLY")
        logger.warning("%s", exc)
        logger.warning("=" * 60)

    except KeyboardInterrupt:
        logger.warning("=" * 60)
        logger.warning("PIPELINE INTERRUPTED WITH CTRL+C")
        logger.warning(
            "Completed output files remain available."
        )
        logger.warning("=" * 60)