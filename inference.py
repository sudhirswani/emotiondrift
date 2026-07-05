from src.pipelines.inference_pipeline import InferencePipeline


def main() -> None:
    """
    Run the complete inference pipeline.
    """

    InferencePipeline().run()


if __name__ == "__main__":
    main()