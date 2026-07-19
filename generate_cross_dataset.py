from src.evaluation.cross_dataset_runner import (
    CrossDatasetRunner,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    runner = CrossDatasetRunner()

    results, output_path = runner.run()

    logger.info("=" * 80)
    logger.info("Cross-Dataset Generalization Summary")
    logger.info("=" * 80)

    for row in results.itertuples(index=False):
        logger.info(
            "%s -> %s | %s | %s | threshold=%s %.4f | "
            "precision=%.4f recall=%.4f f1=%.4f "
            "roc_auc=%.4f pr_auc=%.4f",
            row.source_dataset_name,
            row.target_dataset_name,
            row.feature_set,
            row.model_name,
            row.threshold_type,
            row.threshold,
            row.precision,
            row.recall,
            row.f1,
            row.roc_auc,
            row.pr_auc,
        )

    logger.info("=" * 80)
    logger.info(
        "Saved consolidated cross-dataset results to: %s",
        output_path,
    )


if __name__ == "__main__":
    main()