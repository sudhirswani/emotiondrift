from __future__ import annotations

import sys
from pathlib import Path

from src.reporting.statistical_comparison_reporter import (
    StatisticalComparisonReporter,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def generate_statistical_comparison_report(
    input_path: str | Path | None = None,
    output_directory: str | Path | None = None,
) -> dict[str, Path]:
    """
    Generate dissertation-ready statistical comparison reports.

    Parameters
    ----------
    input_path:
        Optional path to the consolidated statistical comparison
        CSV file.

        When omitted, the path is loaded from config.yaml.

    output_directory:
        Optional directory in which publication-ready CSV files,
        Markdown reports and charts will be saved.

        When omitted, the path is loaded from config.yaml.

    Returns
    -------
    dict[str, Path]
        Mapping of generated report names to output file paths.
    """

    reporter = StatisticalComparisonReporter(
        input_path=input_path,
        output_directory=output_directory,
    )

    return reporter.run()


def main() -> int:
    """
    Command-line entry point.
    """

    logger.info("=" * 70)
    logger.info(
        "Generate Statistical Comparison Report"
    )
    logger.info("=" * 70)

    try:
        generated_files = (
            generate_statistical_comparison_report()
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        logger.exception(
            "Statistical comparison report generation failed: %s",
            exc,
        )

        return 1

    logger.info(
        "Generated %d statistical comparison report files.",
        len(generated_files),
    )

    for report_name, output_path in (
        generated_files.items()
    ):
        logger.info(
            "%-32s %s",
            report_name,
            output_path,
        )

    logger.info("=" * 70)
    logger.info(
        "Statistical Comparison Report Generation Completed"
    )
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )