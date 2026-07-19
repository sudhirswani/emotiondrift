from src.analysis.feature_importance_runner import (
    FeatureImportanceRunner,
)
from src.utils.logger import Logger


logger = Logger.get_logger(__name__)


def main() -> None:
    runner = FeatureImportanceRunner()

    results = runner.run()

    logger.info(
        "Generated feature-importance results:"
    )

    for experiment_name, dataframe in results.items():
        logger.info(
            "%s | features=%d | top_feature=%s",
            experiment_name,
            len(dataframe),
            dataframe.iloc[0]["feature"],
        )


if __name__ == "__main__":
    main()