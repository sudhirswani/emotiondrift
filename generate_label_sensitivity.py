from src.analysis.label_sensitivity_runner import (
    LabelSensitivityRunner,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    runner = LabelSensitivityRunner()

    results, output_paths = runner.run()

    logger.info("=" * 80)
    logger.info("Label Sensitivity Summary")
    logger.info("=" * 80)

    distributions = results["distributions"]

    for row in distributions.itertuples(
        index=False
    ):
        logger.info(
            "%s | %s | positives=%d negatives=%d "
            "positive_rate=%.6f",
            row.dataset_name,
            row.scenario_name,
            row.positive_samples,
            row.negative_samples,
            row.positive_rate,
        )

    logger.info("=" * 80)
    logger.info("Generated label-sensitivity files:")

    for report_name, report_path in (
        output_paths.items()
    ):
        logger.info(
            "%s: %s",
            report_name,
            report_path,
        )


if __name__ == "__main__":
    main()