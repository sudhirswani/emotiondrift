from __future__ import annotations

import sys
from pathlib import Path

from src.reporting.label_sensitivity_reporter import (
    LabelSensitivityReporter,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def generate_label_sensitivity_report(
    input_directory: str | Path | None = None,
    output_directory: str | Path | None = None,
) -> dict[str, Path]:
    """
    Generate dissertation-ready label-sensitivity reports.

    Parameters
    ----------
    input_directory:
        Optional directory containing:

        - label_distribution.csv
        - label_sensitivity_summary.csv

        When omitted, the path is loaded from config.yaml.

    output_directory:
        Optional directory in which generated tables, charts and
        the Markdown report will be saved.

        When omitted, the path is loaded from config.yaml.

    Returns
    -------
    dict[str, Path]
        Mapping of report names to generated file paths.
    """

    reporter = LabelSensitivityReporter(
        input_directory=input_directory,
        output_directory=output_directory,
    )

    return reporter.run()


def main() -> int:
    """
    Command-line entry point.
    """

    logger.info("=" * 70)
    logger.info(
        "Generate Label Sensitivity Report"
    )
    logger.info("=" * 70)

    try:
        generated_files = (
            generate_label_sensitivity_report()
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        logger.exception(
            "Label-sensitivity report generation failed: %s",
            exc,
        )

        return 1

    logger.info(
        "Generated %d label-sensitivity report files.",
        len(generated_files),
    )

    for report_name, output_path in (
        generated_files.items()
    ):
        logger.info(
            "%-28s %s",
            report_name,
            output_path,
        )

    logger.info("=" * 70)
    logger.info(
        "Label Sensitivity Report Generation Completed"
    )
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )