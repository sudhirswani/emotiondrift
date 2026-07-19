from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.threshold_optimizer import (
    ThresholdOptimizer,
)


def make_predictions():
    """
    Synthetic binary classification problem.

    Labels:
        5 positives
        5 negatives

    Scores intentionally overlap so threshold
    optimisation is meaningful.
    """

    y_true = pd.Series(
        [
            0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
        ]
    )

    y_score = pd.Series(
        [
            0.10,
            0.20,
            0.30,
            0.45,
            0.60,
            0.40,
            0.65,
            0.75,
            0.85,
            0.95,
        ]
    )

    return y_true, y_score


def make_optimizer(
    tmp_path: Path,
    objective="f1",
):
    return ThresholdOptimizer(
        objective=objective,
        output_directory=tmp_path,
    )


def test_calculate_metrics(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    metrics = optimizer.calculate_metrics(
        y_true,
        y_score,
        threshold=0.5,
    )

    assert metrics["test_samples"] == 10
    assert metrics["actual_positive"] == 5
    assert metrics["precision"] >= 0
    assert metrics["recall"] >= 0
    assert metrics["f1"] >= 0


def test_build_threshold_table(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    table = optimizer.build_threshold_table(
        y_true,
        y_score,
    )

    assert not table.empty

    assert "threshold" in table.columns
    assert "objective_value" in table.columns
    assert "utility" in table.columns

    assert table["threshold"].is_monotonic_increasing


def test_select_threshold(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    table = optimizer.build_threshold_table(
        y_true,
        y_score,
    )

    best = optimizer.select_threshold(
        table
    )

    assert 0.0 <= best["threshold"] <= 1.0
    assert best["meets_constraints"]


def test_optimize(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    threshold, table, best = optimizer.optimize(
        y_true,
        y_score,
    )

    assert isinstance(
        threshold,
        float,
    )

    assert threshold == best["threshold"]

    assert len(table) > 0


def test_compare_thresholds(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    comparison = optimizer.compare_thresholds(
        y_true,
        y_score,
        optimized_threshold=0.4,
    )

    assert len(comparison) == 2

    assert list(
        comparison["threshold_type"]
    ) == [
        "default",
        "optimized",
    ]


def test_save_results(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    y_true, y_score = make_predictions()

    threshold, table, best = optimizer.optimize(
        y_true,
        y_score,
    )

    comparison = optimizer.compare_thresholds(
        y_true,
        y_score,
        threshold,
    )

    outputs = optimizer.save_results(
        validation_table=table,
        selected_threshold=best,
        test_comparison=comparison,
        dataset_name="ABCD",
        feature_set="temporal",
        model_name="Random Forest",
    )

    for path in outputs.values():
        assert path.exists()


def test_invalid_probability_length(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    with pytest.raises(
        ValueError,
        match="same number of samples",
    ):
        optimizer.optimize(
            pd.Series([0, 1]),
            pd.Series([0.5]),
        )


def test_invalid_probability_range(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        optimizer.optimize(
            pd.Series([0, 1]),
            pd.Series([0.5, 2.0]),
        )


def test_invalid_labels(
    tmp_path,
):
    optimizer = make_optimizer(tmp_path)

    with pytest.raises(
        ValueError,
        match="binary labels",
    ):
        optimizer.optimize(
            pd.Series([0, 2]),
            pd.Series([0.2, 0.8]),
        )


@pytest.mark.parametrize(
    "objective",
    [
        "f1",
        "precision",
        "recall",
        "balanced_accuracy",
        "utility",
    ],
)
def test_supported_objectives(
    tmp_path,
    objective,
):
    optimizer = make_optimizer(
        tmp_path,
        objective=objective,
    )

    y_true, y_score = make_predictions()

    threshold, _, _ = optimizer.optimize(
        y_true,
        y_score,
    )

    assert 0 <= threshold <= 1


def test_reject_invalid_objective(
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="Unsupported threshold objective",
    ):
        ThresholdOptimizer(
            objective="accuracy",
            output_directory=tmp_path,
        )