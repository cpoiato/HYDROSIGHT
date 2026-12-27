"""Verify integration of the canonical historical diameter predictor."""

import pandas as pd
import pytest

from hydrosight.features.feature_engineering import (
    DIAMETER,
    append_diameter_feature,
)


@pytest.fixture
def dataset():
    features = pd.DataFrame({
        "cell_id": ["A", "B", "A", "B"],
        "reference_date": pd.to_datetime([
            "2024-01-01",
            "2024-01-01",
            "2024-02-01",
            "2024-02-01",
        ]),
        "target_6m": [1, 0, 0, 1],
        "breaks_last_12m": [2, 0, 3, 1],
    })

    diameter = pd.DataFrame({
        "cell_id": ["C", "B", "A"],
        DIAMETER: [200.0, 0.0, 150.123456789],
    })

    grid = pd.DataFrame({
        "cell_id": ["A", "B", "C"],
    })

    return features, diameter, grid


def test_diameter_preserves_existing_features(dataset):
    features, diameter, grid = dataset

    original_features = features.copy(deep=True)
    original_diameter = diameter.copy(deep=True)

    result = append_diameter_feature(
        features, diameter, grid
    )

    pd.testing.assert_frame_equal(
        result.drop(columns=DIAMETER),
        original_features,
        check_exact=True,
    )

    assert result[DIAMETER].tolist() == [
        150.123456789,
        0.0,
        150.123456789,
        0.0,
    ]

    assert result.columns[-1] == DIAMETER
    assert len(result) == len(features)

    pd.testing.assert_frame_equal(
        features, original_features
    )
    pd.testing.assert_frame_equal(
        diameter, original_diameter
    )


@pytest.mark.parametrize("transform", [
    lambda d: d.iloc[:-1],
    lambda d: pd.concat([d, d.iloc[[0]]]),
    lambda d: d.assign(cell_id=["C", "B", None]),
    lambda d: d.assign(cell_id=["X", "B", "A"]),
    lambda d: d.drop(columns=DIAMETER),
    lambda d: d.assign(unexpected_column=1),
])
def test_invalid_diameter_artifact_rejected(
    dataset, transform
):
    features, diameter, grid = dataset

    with pytest.raises(ValueError):
        append_diameter_feature(
            features, transform(diameter), grid
        )


def test_duplicate_feature_rejected(dataset):
    features, diameter, grid = dataset
    features[DIAMETER] = 100.0

    with pytest.raises(
        ValueError, match="already exists"
    ):
        append_diameter_feature(
            features, diameter, grid
        )


def test_missing_feature_match_rejected(dataset):
    features, diameter, grid = dataset
    features.loc[0, "cell_id"] = "UNKNOWN"

    with pytest.raises(
        ValueError, match="Missing diameter feature matches"
    ):
        append_diameter_feature(
            features, diameter, grid
        )