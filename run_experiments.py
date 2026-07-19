from src.experiments.experiment_manager import (
    ExperimentManager,
)
from src.utils.logger import Logger
from src.utils.pipeline_control import (
    PipelineControl,
    PipelineStopRequested,
)


logger = Logger.get_logger(__name__)


def main() -> None:
    stop_file = PipelineControl.get_stop_file()

    if stop_file.exists():
        raise PipelineStopRequested(
            f"Cannot start because {stop_file} already exists. "
            "Delete it before running experiments."
        )

    manager = ExperimentManager()

    results = manager.run()

    logger.info(
        "Experiment result preview:\n%s",
        results[
            [
                "dataset_name",
                "feature_set",
                "model_name",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
        ].to_string(index=False),
    )


if __name__ == "__main__":
    main()