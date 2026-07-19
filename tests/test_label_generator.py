import pandas as pd
import pytest

from src.labeling.label_generator import (
    LabelGenerator,
)


def make_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "drift_score": [
                0.20,
                0.50,
                0.70,
            ],
            "flow_variability": [
                0.80,
                1.50,
                2.00,
            ],
            "coping_count": [
                3,
                2,
                1,
            ],
            "distress_count": [
                1,
                3,
                5,
            ],
        }
    )


def test_explicit_thresholds_override_configuration():
    generator = LabelGenerator(
        drift_threshold=0.60,
        flow_variability_threshold=1.75,
        coping_threshold=2,
        distress_threshold=4,
    )

    result = generator.generate(
        make_features()
    )

    assert result[
        "intervention_worthy"
    ].tolist() == [
        0,
        0,
        1,
    ]


def test_baseline_thresholds_generate_expected_labels():
    generator = LabelGenerator(
        drift_threshold=0.50,
        flow_variability_threshold=1.50,
        coping_threshold=2,
        distress_threshold=3,
    )

    result = generator.generate(
        make_features()
    )

    assert result[
        "intervention_worthy"
    ].tolist() == [
        0,
        1,
        1,
    ]


@pytest.mark.parametrize(
    (
        "parameter_name",
        "parameter_value",
    ),
    [
        (
            "drift_threshold",
            -0.1,
        ),
        (
            "flow_variability_threshold",
            -0.1,
        ),
        (
            "coping_threshold",
            -1,
        ),
        (
            "distress_threshold",
            -1,
        ),
    ],
)
def test_negative_thresholds_are_rejected(
    parameter_name,
    parameter_value,
):
    arguments = {
        "drift_threshold": 0.50,
        "flow_variability_threshold": 1.50,
        "coping_threshold": 2,
        "distress_threshold": 3,
    }

    arguments[
        parameter_name
    ] = parameter_value

    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        LabelGenerator(
            **arguments
        )