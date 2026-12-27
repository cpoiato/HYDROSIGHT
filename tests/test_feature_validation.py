"""Quality gate tests for the historical feature dataset."""
import json

import numpy as np
import pandas as pd
import pytest

from hydrosight.features.feature_engineering import (
    DIAMETER,
    validate_feature_dataframe,
)

@pytest.fixture
def dataset():
    targets = pd.DataFrame({
        "cell_id": ["A", "B", "A", "B"],
        "reference_date": pd.to_datetime([
            "2024-01-01", "2024-01-01", "2024-02-01", "2024-02-01"
        ]),
        "target_6m": pd.Series([1, 0, 0, 1], dtype="int8"),
    })
    features = targets.copy()
    for window, values in [
        (1, [0, 1, 0, 2]), (3, [1, 1, 2, 3]),
        (6, [2, 3, 2, 4]), (12, [4, 5, 6, 7]),
        (24, [5, 6, 7, 8]), (36, [6, 7, 8, 9]), (60, [7, 8, 9, 10]),
    ]:
        features[f"breaks_last_{window}m"] = values
    for column, values in {
        "temp_mean_last_30d": [-5.0, -5.0, np.nan, np.nan],
        "temp_min_last_30d": [-15.0, -15.0, -10.0, -10.0],
        "temp_max_last_30d": [4.0, 4.0, 8.0, 8.0],
        "freeze_thaw_days_last_30d": [3, 3, 5, 5],
        "precip_mm_last_30d": [0.0, 0.0, 10.0, 10.0],
        "snow_cm_last_30d": [4.0, 4.0, 0.0, 0.0],
        "temp_mean_missing_days_last_30d": [0, 0, 30, 30],
        "temp_min_missing_days_last_30d": [0, 0, 2, 2],
        "temp_max_missing_days_last_30d": [0, 0, 0, 0],
        "freeze_thaw_missing_days_last_30d": [0, 0, 2, 2],
        "precip_missing_days_last_30d": [0, 0, 1, 1],
        "snow_missing_days_last_30d": [0, 0, 0, 0],
    }.items():
        features[column] = values
    features["neighbor_breaks_last_12m"] = [0, 2, 1, 3]
    features["neighbor_breaks_last_60m"] = [1, 3, 4, 5]
    features[DIAMETER] = [150.0, 0.0, 150.0, 0.0]
    return features, targets


def test_valid_dataset_report_and_input_preservation(dataset):
    features, targets = dataset
    original_features = features.copy(deep=True)
    original_targets = targets.copy(deep=True)
    report = validate_feature_dataframe(features, targets)
    assert report == {
        "status": "PASS",
        "rows": 4,
        "columns": 25,
        "predictor_columns": 22,
        "unique_sectors": 2,
        "reference_dates": 2,
        "first_reference": "2024-01-01T00:00:00",
        "last_reference": "2024-02-01T00:00:00",
        "duplicate_keys": 0,
        "target_positive": 2,
        "target_negative": 2,
        "target_positive_rate": 0.5,
        "temporal_missing_values": 0,
        "weather_missing_values": {
            "temp_mean_last_30d": 2,
            "temp_min_last_30d": 0,
            "temp_max_last_30d": 0,
            "freeze_thaw_days_last_30d": 0,
            "precip_mm_last_30d": 0,
            "snow_cm_last_30d": 0,
        },
    }
    json.dumps(report, allow_nan=False)
    pd.testing.assert_frame_equal(features, original_features)
    pd.testing.assert_frame_equal(targets, original_targets)


def test_row_order_does_not_change_validation(dataset):
    features, targets = dataset
    assert validate_feature_dataframe(
        features.iloc[::-1], targets
    )["status"] == "PASS"


@pytest.mark.parametrize("transform,message", [
    (lambda f: f.iloc[:0], "Feature dataframe is empty"),
    (lambda f: pd.concat([f, f[["cell_id"]]], axis=1), "Duplicate column names"),
    (lambda f: f.drop(columns="target_6m"), "Missing feature columns"),
    (lambda f: f.assign(pipe_length_m=10.0), "Unexpected feature columns"),
    (lambda f: f.iloc[:-1], "Feature row count differs"),
    (lambda f: f.assign(cell_id=["A", "A", "A", "B"]), "Duplicate sector-reference keys"),
    (lambda f: f.assign(cell_id=[None, "B", "A", "B"]), "Missing feature identifiers"),
    (lambda f: f.assign(reference_date=pd.NaT), "Missing feature identifiers"),
    (lambda f: f.assign(reference_date=f.reference_date.astype(str)), "Invalid reference date type"),
    (lambda f: f.assign(reference_date=f.reference_date.dt.tz_localize("UTC")), "Unexpected reference date timezone"),
    (lambda f: f.assign(reference_date=f.reference_date + pd.Timedelta(days=1)), "first day of a month"),
    (lambda f: f.assign(reference_date=f.reference_date + pd.Timedelta(hours=1)), "Reference dates must be normalized"),
    (lambda f: f.assign(target_6m=f.target_6m.astype(float)), "Target must use an integer dtype"),
    (lambda f: f.assign(target_6m=pd.Series([1, pd.NA, 0, 1], dtype="Int8")), "Missing target values"),
    (lambda f: f.assign(target_6m=[2, 0, 0, 1]), "Target values must be binary"),
    (lambda f: f.assign(target_6m=(1-f.target_6m).astype("int8")), "Original target records were modified"),
    (lambda f: f.assign(cell_id=["X", "B", "A", "B"]), "Original target records were modified"),
    (lambda f: f.assign(breaks_last_1m=f.breaks_last_1m.astype(float)), "Invalid temporal feature dtype"),
    (lambda f: f.assign(breaks_last_1m=pd.Series([0, pd.NA, 0, 2], dtype="Int64")), "Missing temporal feature values"),
    (lambda f: f.assign(breaks_last_1m=[-1, 1, 0, 2]), "Negative temporal feature values"),
    (lambda f: f.assign(breaks_last_1m=[9, 1, 0, 2]), "Inconsistent cumulative temporal windows"),
    (lambda f: f.assign(breaks_last_3m=[9, 1, 2, 3]), "Inconsistent cumulative temporal windows"),
    (lambda f: f.assign(breaks_last_6m=[9, 3, 2, 4]), "Inconsistent cumulative temporal windows"),
    (lambda f: f.drop(columns="breaks_last_60m"), "Missing feature columns"),
    (lambda f: f.assign(breaks_last_24m=0), "Inconsistent cumulative temporal windows"),
    (lambda f: f.assign(breaks_last_36m=0), "Inconsistent cumulative temporal windows"),
    (lambda f: f.assign(breaks_last_60m=0), "Inconsistent cumulative temporal windows"),
    (lambda f: f.drop(columns="neighbor_breaks_last_60m"), "Missing feature columns"),
    (lambda f: f.assign(neighbor_breaks_last_12m=1.5), "Invalid neighbor feature dtype"),
    (lambda f: f.assign(neighbor_breaks_last_12m=pd.Series([0, pd.NA, 1, 3], dtype="Int64")), "Missing neighbor feature values"),
    (lambda f: f.assign(neighbor_breaks_last_12m=-1), "Negative neighbor feature values"),
    (lambda f: f.assign(neighbor_breaks_last_12m=99), "Inconsistent neighbor windows"),
    (lambda f: f.assign(temp_min_last_30d="invalid"), "Invalid weather feature dtype"),
    (lambda f: f.assign(temp_min_last_30d=True), "Invalid weather feature dtype"),
    (lambda f: f.assign(temp_min_last_30d=1+2j), "Invalid weather feature dtype"),
    (lambda f: f.assign(temp_min_last_30d=np.inf), "Non-finite weather values"),
    (lambda f: f.assign(temp_min_last_30d=-np.inf), "Non-finite weather values"),
    (lambda f: f.assign(precip_missing_days_last_30d=np.nan), "Missing weather quality indicators"),
    (lambda f: f.assign(precip_missing_days_last_30d=-1), "between 0 and 30"),
    (lambda f: f.assign(precip_missing_days_last_30d=31), "between 0 and 30"),
    (lambda f: f.assign(precip_missing_days_last_30d=1.5), "missing-day counts must be integers"),
    (lambda f: f.assign(freeze_thaw_days_last_30d=-1), "Negative weather measurement"),
    (lambda f: f.assign(precip_mm_last_30d=-1), "Negative weather measurement"),
    (lambda f: f.assign(snow_cm_last_30d=-1), "Negative weather measurement"),
    (lambda f: f.assign(freeze_thaw_days_last_30d=1.5), "Freeze-thaw counts must be integers"),
    (lambda f: f.assign(freeze_thaw_days_last_30d=31), "Freeze-thaw counts exceed available days"),
    (lambda f: f.assign(freeze_thaw_days_last_30d=29), "Freeze-thaw counts exceed available days"),
    (lambda f: f.assign(temp_min_last_30d=np.nan), "Inconsistent weather availability"),
    (lambda f: f.assign(temp_min_missing_days_last_30d=30), "Inconsistent weather availability"),
    (lambda f: f.assign(temp_min_last_30d=[-15., -14., -10., -10.]), "Inconsistent weather features across sectors"),
    (lambda f: f.assign(precip_missing_days_last_30d=[0, 1, 1, 1]), "Inconsistent weather features across sectors"),
    (lambda f: f.drop(columns=DIAMETER),
     "Missing feature columns"),

    (lambda f: f.assign(**{DIAMETER: "invalid"}),
     "Invalid diameter feature dtype"),

    (lambda f: f.assign(**{DIAMETER: True}),
     "Invalid diameter feature dtype"),

    (lambda f: f.assign(**{DIAMETER: 1 + 2j}),
     "Invalid diameter feature dtype"),

    (lambda f: f.assign(**{DIAMETER: np.nan}),
     "Missing diameter feature values"),

    (lambda f: f.assign(**{DIAMETER: np.inf}),
     "Non-finite diameter feature values"),

    (lambda f: f.assign(**{DIAMETER: -1.0}),
     "Negative diameter feature values"),

    (lambda f: f.assign(**{DIAMETER: [150., 0., 200., 0.]}),
     "Inconsistent diameter values across reference dates"),
])
def test_invalid_dataset_is_rejected(dataset, transform, message):
    features, targets = dataset
    with pytest.raises(ValueError, match=message):
        validate_feature_dataframe(transform(features), targets)


@pytest.mark.parametrize("measurement,missing_column", [
    ("temp_mean_last_30d", "temp_mean_missing_days_last_30d"),
    ("temp_min_last_30d", "temp_min_missing_days_last_30d"),
    ("temp_max_last_30d", "temp_max_missing_days_last_30d"),
    ("freeze_thaw_days_last_30d", "freeze_thaw_missing_days_last_30d"),
    ("precip_mm_last_30d", "precip_missing_days_last_30d"),
    ("snow_cm_last_30d", "snow_missing_days_last_30d"),
])
def test_fully_missing_weather_window_is_valid(dataset, measurement, missing_column):
    features, targets = dataset
    features[measurement] = np.nan
    features[missing_column] = 30
    report = validate_feature_dataframe(features, targets)
    assert report["status"] == "PASS"
    assert report["weather_missing_values"][measurement] == len(features)
