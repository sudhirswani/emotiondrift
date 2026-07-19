from src.reporting.threshold_reporter import (
    ThresholdReporter,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    reporter = ThresholdReporter()

    generated_files = reporter.run()

    logger.info(
        "Generated threshold-report files:"
    )

    for report_name, report_path in (
        generated_files.items()
    ):
        logger.info(
            "%s: %s",
            report_name,
            report_path,
        )


if __name__ == "__main__":
    main()