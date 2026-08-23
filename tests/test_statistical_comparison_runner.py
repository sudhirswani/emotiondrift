from pathlib import Path

import pandas as pd
import pytest

from src.analysis.statistical_comparison_runner import (
    StatisticalComparisonRunner,
)


@pytest.fixture
def fold_results_dataframe() -> pd.DataFrame:
    """
    Create representative paired fold-level experiment results.

    Each dataset, feature set and model uses identical repeat,
    fold and fold_index identifiers, allowing valid paired
    statistical comparisons.
    """

    rows: list[dict] = []

    dataset_settings = [
        (
            "abcd",
            "ABCD",
        ),
        (
            "multiwoz24",
            "MultiWOZ 2.4",
        ),
    ]

    feature_offsets = {
        "static": 0.00,
        "temporal": 0.04,
        "lexical": 0.02,
        "combined": 0.08,
    }

    model_offsets = {
        "Logistic Regression": 0.00,
        "Random Forest": 0.03,
    }

    for dataset_key, dataset_name in (
        dataset_settings
    ):
        dataset_offset = (
            0.00
            if dataset_key == "abcd"
            else -0.02
        )

        for feature_set, feature_offset in (
            feature_offsets.items()
        ):
            for model_name, model_offset in (
                model_offsets.items()
            ):
                fold_index = 0

                for repeat in range(
                    1,
                    6,
                ):
                    for fold in range(
                        1,
                        6,
                    ):
                        fold_index += 1

                        fold_offset = (
                            fold_index
                            * 0.002
                        )

                        base_score = (
                            0.60
                            + dataset_offset
                            + feature_offset
                            + model_offset
                            + fold_offset
                        )

                        rows.append(
                            {
                                "dataset_key": (
                                    dataset_key
                                ),
                                "dataset_name": (
                                    dataset_name
                                ),
                                "feature_set": (
                                    feature_set
                                ),
                                "model_name": (
                                    model_name
                                ),
                                "repeat": repeat,
                                "fold": fold,
                                "fold_index": (
                                    fold_index
                                ),
                                "accuracy": min(
                                    base_score
                                    + 0.12,
                                    0.99,
                                ),
                                "balanced_accuracy": min(
                                    base_score
                                    + 0.04,
                                    0.999,
                                ),
                                "precision": min(
                                    base_score
                                    + 0.02,
                                    0.999,
                                ),
                                "recall": min(
                                    base_score
                                    - 0.01,
                                    0.999,
                                ),
                                "f1": min(
                                    base_score,
                                    0.999,
                                ),
                                "roc_auc": min(
                                    base_score
                                    + 0.15,
                                    0.999,
                                ),
                                "pr_auc": min(
                                    base_score
                                    + 0.10,
                                    0.999,
                                ),
                            }
                        )

    return pd.DataFrame(
        rows
    )


@pytest.fixture
def cross_validation_directory(
    tmp_path: Path,
    fold_results_dataframe: pd.DataFrame,
) -> Path:
    """
    Save representative per-experiment cross-validation fold
    files using the existing project naming convention.
    """

    input_directory = (
        tmp_path
        / "cross_validation"
    )

    input_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    grouped = fold_results_dataframe.groupby(
        [
            "dataset_key",
            "feature_set",
            "model_name",
        ],
        sort=True,
    )

    for (
        dataset_key,
        feature_set,
        model_name,
    ), experiment in grouped:
        model_key = (
            model_name
            .lower()
            .replace(
                " ",
                "_",
            )
        )

        filename = (
            f"{dataset_key}_"
            f"{feature_set}_"
            f"{model_key}_cv_folds.csv"
        )

        fold_data = experiment[
            [
                "repeat",
                "fold",
                "fold_index",
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
            ]
        ].copy()

        fold_data.to_csv(
            input_directory
            / filename,
            index=False,
        )

    return input_directory

def test_runner_uses_explicit_paths(
    tmp_path: Path,
) -> None:
    input_directory = (
        tmp_path
        / "cross_validation"
    )

    output_directory = (
        tmp_path
        / "output"
    )

    runner = StatisticalComparisonRunner(
        input_directory=input_directory,
        output_directory=output_directory,
    )

    assert (
        runner.input_directory
        == input_directory
    )

    assert (
        runner.output_directory
        == output_directory
    )


def test_runner_uses_explicit_statistical_settings(
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "cross_validation"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        confidence_level=0.90,
        bootstrap_iterations=500,
        random_state=17,
        significance_level=0.01,
    )

    assert (
        runner.analyzer.confidence_level
        == 0.90
    )

    assert (
        runner.analyzer.bootstrap_iterations
        == 500
    )

    assert (
        runner.analyzer.random_state
        == 17
    )

    assert (
        runner.analyzer.significance_level
        == 0.01
    )


def test_load_results_raises_when_directory_missing(
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "missing"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "Cross-validation results directory "
            "was not found"
        ),
    ):
        runner.load_results()

def test_load_results_raises_when_no_fold_files_found(
    tmp_path: Path,
) -> None:
    input_directory = (
        tmp_path
        / "cross_validation"
    )

    input_directory.mkdir()

    runner = StatisticalComparisonRunner(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        FileNotFoundError,
        match=(
            "No cross-validation fold files "
            "were found"
        ),
    ):
        runner.load_results()

def test_load_results_rejects_missing_columns(
    tmp_path: Path,
) -> None:
    input_directory = (
        tmp_path
        / "cross_validation"
    )

    input_directory.mkdir()

    pd.DataFrame(
        {
            "repeat": [
                1,
                1,
            ],
            "fold": [
                1,
                2,
            ],
            "fold_index": [
                1,
                2,
            ],
            "f1": [
                0.70,
                0.72,
            ],
        }
    ).to_csv(
        input_directory
        / (
            "abcd_combined_"
            "random_forest_cv_folds.csv"
        ),
        index=False,
    )

    runner = StatisticalComparisonRunner(
        input_directory=input_directory,
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Cross-validation fold file "
            "is missing columns"
        ),
    ):
        runner.load_results()


def test_load_results_rejects_duplicate_experiment_folds(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    duplicate_path = (
        cross_validation_directory
        / (
            "abcd_combined_"
            "random_forest_cv_folds.csv"
        )
    )

    data = pd.read_csv(
        duplicate_path
    )

    data = pd.concat(
        [
            data,
            data.iloc[
                [
                    0,
                ]
            ],
        ],
        ignore_index=True,
    )

    data.to_csv(
        duplicate_path,
        index=False,
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Duplicate statistical-comparison "
            "fold rows were found"
        ),
    ):
        runner.load_results()


def test_load_results_rejects_missing_metric_values(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    file_path = (
        cross_validation_directory
        / (
            "abcd_combined_"
            "random_forest_cv_folds.csv"
        )
    )

    invalid = pd.read_csv(
        file_path
    )

    invalid.loc[
        0,
        "f1",
    ] = None

    invalid.to_csv(
        file_path,
        index=False,
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Statistical-comparison metrics "
            "contain missing values"
        ),
    ):
        runner.load_results()


def test_load_results_sorts_deterministically(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    results = runner.load_results()

    expected = results.sort_values(
        [
            "dataset_name",
            "feature_set",
            "model_name",
            "fold_index",
        ]
    ).reset_index(
        drop=True
    )

    pd.testing.assert_frame_equal(
        results,
        expected,
    )

def test_pair_experiments_aligns_rows_by_fold_index(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    baseline = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "static"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "combined"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison = comparison.sort_values(
        "fold_index",
        ascending=False,
    )

    paired = runner.pair_experiments(
        baseline=baseline,
        comparison=comparison,
        metric="f1",
    )

    assert paired[
        "fold_index"
    ].tolist() == list(
        range(
            1,
            26,
        )
    )

    assert paired[
        "repeat"
    ].tolist() == (
        [
            1,
        ]
        * 5
        + [
            2,
        ]
        * 5
        + [
            3,
        ]
        * 5
        + [
            4,
        ]
        * 5
        + [
            5,
        ]
        * 5
    )

    assert paired[
        "fold"
    ].tolist() == (
        [
            1,
            2,
            3,
            4,
            5,
        ]
        * 5
    )

    assert (
        paired[
            "comparison_value"
        ]
        > paired[
            "baseline_value"
        ]
    ).all()


def test_pair_experiments_rejects_unmatched_fold_indices(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    baseline = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "static"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "combined"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison = comparison[
        comparison[
            "fold_index"
        ]
        != 25
    ]

    with pytest.raises(
        ValueError,
        match=(
            "Paired experiments do not contain "
            "identical fold_index identifiers"
        ),
    ):
        runner.pair_experiments(
            baseline=baseline,
            comparison=comparison,
            metric="f1",
        )

def test_pair_experiments_rejects_inconsistent_repeat_fold_mapping(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    baseline = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "static"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison = fold_results_dataframe[
        (
            fold_results_dataframe[
                "dataset_key"
            ]
            == "abcd"
        )
        & (
            fold_results_dataframe[
                "feature_set"
            ]
            == "combined"
        )
        & (
            fold_results_dataframe[
                "model_name"
            ]
            == "Logistic Regression"
        )
    ].copy()

    comparison.loc[
        comparison[
            "fold_index"
        ]
        == 1,
        "repeat",
    ] = 2

    with pytest.raises(
        ValueError,
        match=(
            "Paired experiments contain inconsistent "
            "repeat-fold mappings"
        ),
    ):
        runner.pair_experiments(
            baseline=baseline,
            comparison=comparison,
            metric="f1",
        )

def test_compare_models_compares_logistic_and_random_forest(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.compare_models(
        fold_results_dataframe
    )

    expected_comparisons = (
        2
        * 4
        * 3
    )

    assert len(
        results
    ) == expected_comparisons

    assert set(
        results[
            "comparison_type"
        ]
    ) == {
        "model",
    }

    assert set(
        results[
            "baseline_name"
        ]
    ) == {
        "Logistic Regression",
    }

    assert set(
        results[
            "comparison_name"
        ]
    ) == {
        "Random Forest",
    }

    assert set(
        results["metric"]
    ) == {
        "f1",
        "roc_auc",
        "pr_auc",
    }

    assert set(
        results[
            "observation_count"
        ]
    ) == {
        25,
    }


def test_compare_models_preserves_dataset_and_feature_identity(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.compare_models(
        fold_results_dataframe
    )

    row = results[
        (
            results["dataset_key"]
            == "abcd"
        )
        & (
            results["feature_set"]
            == "combined"
        )
        & (
            results["metric"]
            == "f1"
        )
    ].iloc[0]

    assert (
        row["dataset_name"]
        == "ABCD"
    )

    assert (
        row["baseline_name"]
        == "Logistic Regression"
    )

    assert (
        row["comparison_name"]
        == "Random Forest"
    )

    assert (
        row["improvement_direction"]
        == "comparison_better"
    )


def test_compare_feature_sets_generates_planned_pairs(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.compare_feature_sets(
        fold_results_dataframe
    )

    expected_pairs = {
        (
            "static",
            "temporal",
        ),
        (
            "static",
            "lexical",
        ),
        (
            "static",
            "combined",
        ),
        (
            "temporal",
            "combined",
        ),
        (
            "lexical",
            "combined",
        ),
    }

    actual_pairs = set(
        zip(
            results[
                "baseline_name"
            ],
            results[
                "comparison_name"
            ],
        )
    )

    assert actual_pairs == expected_pairs

    expected_rows = (
        2
        * 2
        * 5
        * 3
    )

    assert len(
        results
    ) == expected_rows

    assert set(
        results[
            "comparison_type"
        ]
    ) == {
        "feature_set",
    }
    assert set(
        results[
            "observation_count"
        ]
    ) == {
        25,
    }

def test_load_results_rejects_duplicate_fold_index(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    file_path = (
        cross_validation_directory
        / (
            "abcd_combined_"
            "random_forest_cv_folds.csv"
        )
    )

    invalid = pd.read_csv(
        file_path
    )

    invalid.loc[
        1,
        "fold_index",
    ] = invalid.loc[
        0,
        "fold_index",
    ]

    invalid.to_csv(
        file_path,
        index=False,
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Duplicate statistical-comparison "
            "fold rows were found"
        ),
    ):
        runner.load_results()

def test_compare_feature_sets_preserves_model_identity(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.compare_feature_sets(
        fold_results_dataframe
    )

    assert set(
        results[
            "model_name"
        ]
    ) == {
        "Logistic Regression",
        "Random Forest",
    }


def test_run_comparisons_combines_model_and_feature_results(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.run_comparisons(
        fold_results_dataframe
    )

    assert set(
        results[
            "comparison_type"
        ]
    ) == {
        "model",
        "feature_set",
    }

    assert len(
        results
    ) == (
        24
        + 60
    )


def test_run_comparisons_returns_expected_columns(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
        bootstrap_iterations=100,
    )

    results = runner.run_comparisons(
        fold_results_dataframe
    )

    expected_columns = {
        "comparison_type",
        "dataset_key",
        "dataset_name",
        "feature_set",
        "model_name",
        "baseline_name",
        "comparison_name",
        "metric",
        "observation_count",
        "baseline_mean",
        "baseline_std",
        "comparison_mean",
        "comparison_std",
        "mean_difference",
        "median_difference",
        "confidence_level",
        "confidence_interval_lower",
        "confidence_interval_upper",
        "wilcoxon_statistic",
        "p_value",
        "significance_level",
        "is_significant",
        "paired_effect_size",
        "effect_size_magnitude",
        "improvement_direction",
    }

    assert set(
        results.columns
    ) == expected_columns


def test_save_results_creates_csv(
    fold_results_dataframe: pd.DataFrame,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "output"
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            output_directory
        ),
        bootstrap_iterations=100,
    )

    comparison_results = (
        runner.run_comparisons(
            fold_results_dataframe
        )
    )

    outputs = runner.save_results(
        comparison_results
    )

    assert set(
        outputs
    ) == {
        "statistical_comparisons",
    }

    output_path = outputs[
        "statistical_comparisons"
    ]

    assert output_path.exists()

    assert (
        output_path.name
        == "statistical_comparisons.csv"
    )

    saved = pd.read_csv(
        output_path
    )

    assert len(
        saved
    ) == len(
        comparison_results
    )


def test_save_results_rejects_empty_dataframe(
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            tmp_path
            / "unused"
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Cannot save empty statistical "
            "comparison results"
        ),
    ):
        runner.save_results(
            pd.DataFrame()
        )


def test_run_loads_compares_and_saves(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    output_directory = (
        tmp_path
        / "output"
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            output_directory
        ),
        bootstrap_iterations=100,
    )

    results, outputs = runner.run()

    assert not results.empty

    assert (
        outputs[
            "statistical_comparisons"
        ].exists()
    )

    assert set(
        results[
            "comparison_type"
        ]
    ) == {
        "model",
        "feature_set",
    }

def test_discover_fold_files_returns_only_fold_files(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    (
        cross_validation_directory
        / "abcd_combined_random_forest_cv_summary.csv"
    ).write_text(
        "metric,mean\nf1,0.8\n",
        encoding="utf-8",
    )

    (
        cross_validation_directory
        / "cv_summary.csv"
    ).write_text(
        "metric,mean\nf1,0.8\n",
        encoding="utf-8",
    )

    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    files = runner.discover_fold_files()

    assert files

    assert all(
        path.name.endswith(
            "_cv_folds.csv"
        )
        for path in files
    )

    assert all(
        "_cv_summary.csv"
        not in path.name
        for path in files
    )


def test_discover_fold_files_sorts_deterministically(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    files = runner.discover_fold_files()

    assert files == sorted(
        files
    )

@pytest.mark.parametrize(
    (
        "filename",
        "expected",
    ),
    [
        (
            "abcd_combined_logistic_regression_cv_folds.csv",
            (
                "abcd",
                "ABCD",
                "combined",
                "Logistic Regression",
            ),
        ),
        (
            "multiwoz_2_4_temporal_random_forest_cv_folds.csv",
            (
                "multiwoz_2_4",
                "MultiWOZ 2.4",
                "temporal",
                "Random Forest",
            ),
        ),
        (
            "taskmaster_tm1_tm4_lexical_random_forest_cv_folds.csv",
            (
                "taskmaster_tm1_tm4",
                "Taskmaster TM1-TM4",
                "lexical",
                "Random Forest",
            ),
        ),
    ],
)
def test_parse_experiment_identity(
    filename: str,
    expected: tuple[str, str, str, str],
) -> None:
    path = Path(
        filename
    )

    assert (
        StatisticalComparisonRunner
        .parse_experiment_identity(
            path
        )
        == expected
    )


def test_parse_experiment_identity_rejects_invalid_filename() -> None:
    with pytest.raises(
        ValueError,
        match=(
            "Unable to parse cross-validation "
            "fold filename"
        ),
    ):
        (
            StatisticalComparisonRunner
            .parse_experiment_identity(
                Path(
                    "unexpected_file.csv"
                )
            )
        )

def test_load_results_adds_experiment_identity(
    cross_validation_directory: Path,
    tmp_path: Path,
) -> None:
    runner = StatisticalComparisonRunner(
        input_directory=(
            cross_validation_directory
        ),
        output_directory=(
            tmp_path
            / "output"
        ),
    )

    results = runner.load_results()

    assert set(
        results[
            "dataset_key"
        ]
    ) == {
        "abcd",
        "multiwoz24",
    }

    assert set(
        results[
            "dataset_name"
        ]
    ) == {
        "ABCD",
        "MultiWOZ 2.4",
    }

    assert set(
        results[
            "feature_set"
        ]
    ) == {
        "static",
        "temporal",
        "lexical",
        "combined",
    }

    assert set(
        results[
            "model_name"
        ]
    ) == {
        "Logistic Regression",
        "Random Forest",
    }
    assert set(
        results[
            "repeat"
        ]
    ) == {
        1,
        2,
        3,
        4,
        5,
    }

    assert set(
        results[
            "fold"
        ]
    ) == {
        1,
        2,
        3,
        4,
        5,
    }

    assert set(
        results[
            "fold_index"
        ]
    ) == set(
        range(
            1,
            26,
        )
    )