from src.evaluation.threshold_optimization_runner import (
    ThresholdOptimizationRunner,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    runner = ThresholdOptimizationRunner()

    results = runner.run()

    logger.info("=" * 80)
    logger.info("Threshold Optimization Summary")
    logger.info("=" * 80)

    for experiment_name, result in results.items():
        comparison = result["test_comparison"]

        default = comparison[
            comparison["threshold_type"] == "default"
        ].iloc[0]

        optimized = comparison[
            comparison["threshold_type"] == "optimized"
        ].iloc[0]

        logger.info("")
        logger.info(experiment_name)
        logger.info(
            "Selected Threshold : %.4f",
            result["optimized_threshold"],
        )
        logger.info(
            "Default   F1 : %.4f",
            default["f1"],
        )
        logger.info(
            "Optimized F1 : %.4f",
            optimized["f1"],
        )
        logger.info(
            "Default Precision : %.4f",
            default["precision"],
        )
        logger.info(
            "Optimized Precision : %.4f",
            optimized["precision"],
        )
        logger.info(
            "Default Recall : %.4f",
            default["recall"],
        )
        logger.info(
            "Optimized Recall : %.4f",
            optimized["recall"],
        )

    logger.info("=" * 80)


if __name__ == "__main__":
    main()