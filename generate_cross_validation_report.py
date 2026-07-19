from src.reporting.cross_validation_reporter import (
    CrossValidationReporter,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    reporter = CrossValidationReporter()

    generated_files = reporter.run()

    logger.info(
        "Generated cross-validation report files:"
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