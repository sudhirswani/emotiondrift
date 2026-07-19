from pathlib import Path

import pandas as pd
import pytest

from src.reporting.cross_dataset_reporter import (
    CrossDatasetReporter,
)


def make_cross_dataset_results() -> pd.DataFrame:
    """
    Create representative cross-dataset results for:

    - two feature sets;
    - two threshold modes;
    - all six directed dataset-transfer pairs.
    """

    dataset_names = {
        "abcd": "ABCD",
        "multiwoz24": "MultiWOZ 2.4",
        "taskmaster": "Taskmaster TM1-TM4",
    }

    transfer_pairs = [
        ("abcd", "multiwoz24"),
        ("abcd", "taskmaster"),
        ("multiwoz24", "abcd"),
        ("multiwoz24", "taskmaster"),
        ("taskmaster", "abcd"),
        ("taskmaster", "multiwoz24"),
    ]

    combined_optimized_f1 = {
        ("abcd", "multiwoz24"): 0.49,
        ("abcd", "taskmaster"): 0.64,
        ("multiwoz24", "abcd"): 0.67,
        ("multiwoz24", "taskmaster"): 0.68,
        ("taskmaster", "abcd"): 0.67,
        ("taskmaster", "multiwoz24"): 0.80,
    }

    temporal_optimized_f1 = {
        ("abcd", "multiwoz24"): 0.12,
        ("abcd", "taskmaster"): 0.00,
        ("multiwoz24", "abcd"): 0.26,
        ("multiwoz24", "taskmaster"): 0.15,
        ("taskmaster", "abcd"): 0.00,
        ("taskmaster", "multiwoz24"): 0.00,
    }

    rows = []

    for feature_set in [
        "combined",
        "temporal",
    ]:
        for source_key, target_key in transfer_pairs:
            optimized_f1 = (
                combined_optimized_f1[
                    (source_key, target_key)
                ]
                if feature_set == "combined"
                else temporal_optimized_f1[
                    (source_key, target_key)
                ]
            )

            default_f1 = max(
                0.0,
                optimized_f1 - 0.20,
            )

            for threshold_type, threshold, f1 in [
                (
                    "default",
                    0.50,
                    default_f1,
                ),
                (
                    "source_optimized",
                    0.20,
                    optimized_f1,
                ),
            ]:
                recall = min(
                    1.0,
                    f1 + 0.15,
                )

                precision = (
                    0.0
                    if f1 == 0.0
                    else max(
                        0.01,
                        f1 - 0.05,
                    )
                )

                rows.append(
                    {
                        "source_dataset_key": (
                            source_key
                        ),
                        "source_dataset_name": (
                            dataset_names[
                                source_key
                            ]
                        ),
                        "target_dataset_key": (
                            target_key
                        ),
                        "target_dataset_name": (
                            dataset_names[
                                target_key
                            ]
                        ),
                        "feature_set": feature_set,
                        "model_name": (
                            "Random Forest"
                        ),
                        "threshold_type": (
                            threshold_type
                        ),
                        "threshold": threshold,
                        "source_training_samples": (
                            1000
                        ),
                        "source_positive_samples": (
                            20
                        ),
                        "source_feature_count": (
                            12
                        ),
                        "test_samples": 500,
                        "actual_positive": 10,
                        "predicted_positive": (
                            0
                            if f1 == 0.0
                            else 12
                        ),
                        "true_negative": (
                            488
                            if f1 == 0.0
                            else 480
                        ),
                        "false_positive": (
                            0
                            if f1 == 0.0
                            else 8
                        ),
                        "false_negative": (
                            10
                            if f1 == 0.0
                            else 3
                        ),
                        "true_positive": (
                            0
                            if f1 == 0.0
                            else 7
                        ),
                        "accuracy": 0.96,
                        "balanced_accuracy": (
                            0.50
                            if f1 == 0.0
                            else 0.82
                        ),
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "specificity": 0.98,
                        "roc_auc": (
                            0.99
                            if feature_set
                            == "combined"
                            else 0.95
                        ),
                        "pr_auc": (
                            0.80
                            if feature_set
                            == "combined"
                            else 0.18
                        ),
                    }
                )

    return pd.DataFrame(rows)


def write_results_file(
    tmp_path: Path,
) -> Path:
    results_path = (
        tmp_path
        / "cross_dataset_results.csv"
    )

    make_cross_dataset_results().to_csv(
        results_path,
        index=False,
    )

    return results_path


def make_reporter(
    tmp_path: Path,
) -> CrossDatasetReporter:
    return CrossDatasetReporter(
        input_path=(
            tmp_path
            / "cross_dataset_results.csv"
        ),
        output_directory=(
            tmp_path
            / "reporter"
        ),
    )


def test_load_results(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    assert len(results) == 24

    assert results[
        "source_dataset_key"
    ].nunique() == 3

    assert results[
        "target_dataset_key"
    ].nunique() == 3

    assert set(
        results["feature_set"]
    ) == {
        "combined",
        "temporal",
    }

    assert set(
        results["threshold_type"]
    ) == {
        "default",
        "source_optimized",
    }


def test_missing_input_file_is_rejected(
    tmp_path: Path,
):
    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="Cross-dataset result file",
    ):
        reporter.load_results()


def test_empty_input_file_is_rejected(
    tmp_path: Path,
):
    pd.DataFrame().to_csv(
        tmp_path
        / "cross_dataset_results.csv",
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        reporter.load_results()


def test_missing_required_columns_are_rejected(
    tmp_path: Path,
):
    dataframe = (
        make_cross_dataset_results()
        .drop(
            columns=[
                "pr_auc",
            ]
        )
    )

    dataframe.to_csv(
        tmp_path
        / "cross_dataset_results.csv",
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="missing columns",
    ):
        reporter.load_results()


def test_same_source_and_target_rows_are_rejected(
    tmp_path: Path,
):
    dataframe = (
        make_cross_dataset_results()
    )

    dataframe.loc[
        0,
        "target_dataset_key",
    ] = dataframe.loc[
        0,
        "source_dataset_key",
    ]

    dataframe.to_csv(
        tmp_path
        / "cross_dataset_results.csv",
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="different source and target",
    ):
        reporter.load_results()


def test_duplicate_result_rows_are_rejected(
    tmp_path: Path,
):
    dataframe = (
        make_cross_dataset_results()
    )

    dataframe = pd.concat(
        [
            dataframe,
            dataframe.iloc[
                [
                    0,
                ]
            ],
        ],
        ignore_index=True,
    )

    dataframe.to_csv(
        tmp_path
        / "cross_dataset_results.csv",
        index=False,
    )

    reporter = make_reporter(
        tmp_path
    )

    with pytest.raises(
        ValueError,
        match="Duplicate cross-dataset result",
    ):
        reporter.load_results()


def test_create_summary_table(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    summary = reporter.create_summary_table(
        results
    )

    assert len(summary) == 24

    assert summary.columns.tolist() == [
        "source_dataset_name",
        "target_dataset_name",
        "feature_set",
        "model_name",
        "threshold_type",
        "threshold",
        "actual_positive",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "false_positive",
        "false_negative",
        "true_positive",
    ]


def test_create_transfer_matrix_for_combined_optimized(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    matrix = reporter.create_transfer_matrix(
        results=results,
        feature_set="combined",
        threshold_type=(
            "source_optimized"
        ),
        metric="f1",
    )

    assert matrix.shape == (
        3,
        3,
    )

    assert pd.isna(
        matrix.loc[
            "ABCD",
            "ABCD",
        ]
    )

    assert matrix.loc[
        "ABCD",
        "MultiWOZ 2.4",
    ] == pytest.approx(
        0.49
    )

    assert matrix.loc[
        "Taskmaster TM1-TM4",
        "MultiWOZ 2.4",
    ] == pytest.approx(
        0.80
    )


def test_transfer_matrix_rejects_unknown_metric(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    with pytest.raises(
        ValueError,
        match="metric",
    ):
        reporter.create_transfer_matrix(
            results=results,
            feature_set="combined",
            threshold_type=(
                "source_optimized"
            ),
            metric="unknown_metric",
        )


def test_transfer_matrix_rejects_missing_subset(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    with pytest.raises(
        ValueError,
        match="No cross-dataset rows",
    ):
        reporter.create_transfer_matrix(
            results=results,
            feature_set="static",
            threshold_type=(
                "source_optimized"
            ),
            metric="f1",
        )


def test_create_threshold_comparison(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    comparison = (
        reporter.create_threshold_comparison(
            results
        )
    )

    assert len(comparison) == 4

    assert set(
        comparison["feature_set"]
    ) == {
        "combined",
        "temporal",
    }

    assert set(
        comparison["threshold_type"]
    ) == {
        "default",
        "source_optimized",
    }

    required_columns = {
        "feature_set",
        "threshold_type",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "mean_roc_auc",
        "mean_pr_auc",
        "experiment_count",
    }

    assert required_columns.issubset(
        comparison.columns
    )

    assert (
        comparison["experiment_count"]
        == 6
    ).all()


def test_combined_optimized_mean_f1_exceeds_temporal(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    comparison = (
        reporter.create_threshold_comparison(
            results
        )
    )

    combined_f1 = comparison[
        (
            comparison["feature_set"]
            == "combined"
        )
        & (
            comparison["threshold_type"]
            == "source_optimized"
        )
    ].iloc[0]["mean_f1"]

    temporal_f1 = comparison[
        (
            comparison["feature_set"]
            == "temporal"
        )
        & (
            comparison["threshold_type"]
            == "source_optimized"
        )
    ].iloc[0]["mean_f1"]

    assert combined_f1 > temporal_f1


def test_create_source_summary(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    source_summary = (
        reporter.create_source_summary(
            results=results,
            feature_set="combined",
            threshold_type=(
                "source_optimized"
            ),
        )
    )

    assert len(source_summary) == 3

    assert set(
        source_summary[
            "source_dataset_name"
        ]
    ) == {
        "ABCD",
        "MultiWOZ 2.4",
        "Taskmaster TM1-TM4",
    }

    assert {
        "mean_f1",
        "mean_pr_auc",
        "mean_recall",
        "target_count",
    }.issubset(
        source_summary.columns
    )

    assert (
        source_summary["target_count"]
        == 2
    ).all()


def test_create_target_summary(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    target_summary = (
        reporter.create_target_summary(
            results=results,
            feature_set="combined",
            threshold_type=(
                "source_optimized"
            ),
        )
    )

    assert len(target_summary) == 3

    assert set(
        target_summary[
            "target_dataset_name"
        ]
    ) == {
        "ABCD",
        "MultiWOZ 2.4",
        "Taskmaster TM1-TM4",
    }

    assert {
        "mean_f1",
        "mean_pr_auc",
        "mean_recall",
        "source_count",
    }.issubset(
        target_summary.columns
    )

    assert (
        target_summary["source_count"]
        == 2
    ).all()


def test_save_markdown_table(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    summary = reporter.create_summary_table(
        reporter.load_results()
    )

    output_path = (
        tmp_path
        / "summary.md"
    )

    reporter.save_markdown_table(
        dataframe=summary,
        output_path=output_path,
        title=(
            "Cross-Dataset Summary"
        ),
    )

    assert output_path.exists()

    content = output_path.read_text(
        encoding="utf-8"
    )

    assert (
        "# Cross-Dataset Summary"
        in content
    )

    assert "ABCD" in content
    assert "MultiWOZ 2.4" in content


def test_plot_transfer_heatmap_creates_file(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    matrix = reporter.create_transfer_matrix(
        results=results,
        feature_set="combined",
        threshold_type=(
            "source_optimized"
        ),
        metric="f1",
    )

    output_path = (
        reporter.plot_transfer_heatmap(
            matrix=matrix,
            feature_set="combined",
            threshold_type=(
                "source_optimized"
            ),
            metric="f1",
        )
    )

    assert output_path.exists()

    assert output_path.suffix == ".png"


def test_plot_threshold_comparison_creates_file(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    comparison = (
        reporter.create_threshold_comparison(
            reporter.load_results()
        )
    )

    output_path = (
        reporter.plot_threshold_comparison(
            comparison
        )
    )

    assert output_path.exists()
    assert output_path.suffix == ".png"


def test_plot_source_transfer_creates_file(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    source_summary = (
        reporter.create_source_summary(
            results=reporter.load_results(),
            feature_set="combined",
            threshold_type=(
                "source_optimized"
            ),
        )
    )

    output_path = (
        reporter.plot_source_transfer(
            source_summary
        )
    )

    assert output_path.exists()
    assert output_path.suffix == ".png"


def test_save_reports_generates_expected_outputs(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    results = reporter.load_results()

    generated = reporter.save_reports(
        results
    )

    expected_keys = {
        "summary_csv",
        "summary_markdown",
        "threshold_comparison_csv",
        "source_summary_csv",
        "target_summary_csv",
        "combined_transfer_matrix_csv",
        "temporal_transfer_matrix_csv",
        "combined_heatmap",
        "temporal_heatmap",
        "threshold_comparison_plot",
        "source_transfer_plot",
    }

    assert set(generated) == (
        expected_keys
    )

    for output_path in (
        generated.values()
    ):
        assert output_path.exists()


def test_run_generates_all_reports(
    tmp_path: Path,
):
    write_results_file(
        tmp_path
    )

    reporter = make_reporter(
        tmp_path
    )

    generated = reporter.run()

    assert generated[
        "summary_csv"
    ].exists()

    assert generated[
        "combined_heatmap"
    ].exists()

    assert generated[
        "temporal_heatmap"
    ].exists()

    assert generated[
        "threshold_comparison_plot"
    ].exists()