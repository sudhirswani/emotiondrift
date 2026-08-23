from __future__ import annotations

import sys
from pathlib import Path

from src.analysis.statistical_comparison_runner import (
    StatisticalComparisonRunner,
)
from src.utils.logger import Logger
import pandas as pd


logger = Logger.get_logger(__name__)


def generate_statistical_comparisons(
    input_directory: str | Path | None = None,
    output_directory: str | Path | None = None,
) -> tuple[
    pd.DataFrame,
    dict[str, Path],
]:
    """
    Run paired statistical comparisons across cross-validation
    fold files.

    Parameters
    ----------
    input_directory:
        Optional directory containing per-experiment files matching:

            *_cv_folds.csv

        When omitted, the directory is loaded from config.yaml.

    output_directory:
        Optional directory in which the consolidated statistical
        comparison CSV will be saved.

        When omitted, the directory is loaded from config.yaml.

    Returns
    -------
    tuple
        A pair containing:

        - the consolidated statistical comparison DataFrame;
        - a mapping of generated output names to paths.
    """

    runner = StatisticalComparisonRunner(
        input_directory=input_directory,
        output_directory=output_directory,
    )

    return runner.run()


def main() -> int:
    """
    Command-line entry point.
    """

    logger.info("=" * 70)
    logger.info(
        "Generate Statistical Comparisons"
    )
    logger.info("=" * 70)

    try:
        comparison_results, generated_files = (
            generate_statistical_comparisons()
        )

    except (
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        logger.exception(
            "Statistical comparison generation failed: %s",
            exc,
        )

        return 1

    logger.info(
        "Generated %d statistical comparison rows.",
        len(
            comparison_results
        ),
    )

    logger.info(
        "Generated %d statistical comparison files.",
        len(
            generated_files
        ),
    )

    for output_name, output_path in (
        generated_files.items()
    ):
        logger.info(
            "%-28s %s",
            output_name,
            output_path,
        )

    logger.info("=" * 70)
    logger.info(
        "Statistical Comparison Generation Completed"
    )
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(
        main()
    )