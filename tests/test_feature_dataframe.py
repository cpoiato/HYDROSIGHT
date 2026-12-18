"""Regression tests for the historical feature joins (test-only synthetic data)."""
import pandas as pd
import pytest

from hydrosight.features.feature_engineering import build_feature_dataframe


@pytest.fixture
def frames():
    dates = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-01-01"])
    target = pd.DataFrame({
        "cell_id": ["A", "A", "B"],
        "reference_date": dates,
        "target_6m": [1, 0, 0],
    })
    temporal = target[["cell_id", "reference_date"]].copy()
    for window in (1, 3, 6, 12, 24, 36, 60):
        temporal[f"breaks_last_{window}m"] = [1, 2, 0]
    weather = pd.DataFrame({
        "reference_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "temp_mean_last_30d": [2.0, float("nan")],
        "temp_min_last_30d": [-4.0, -3.0],
        "temp_max_last_30d": [8.0, 7.0],
        "freeze_thaw_days_last_30d": [4, 5],
        "precip_mm_last_30d": [10.0, 12.0],
        "snow_cm_last_30d": [5.0, 6.0],
        "temp_mean_missing_days_last_30d": [0, 30],
        "temp_min_missing_days_last_30d": [0, 0],
        "temp_max_missing_days_last_30d": [0, 0],
        "freeze_thaw_missing_days_last_30d": [0, 0],
        "precip_missing_days_last_30d": [0, 0],
        "snow_missing_days_last_30d": [0, 0],
    })
    return target, temporal, weather


def test_consolidation_preserves_keys_targets_and_missing_weather(frames):
    target, temporal, weather = frames
    originals = [frame.copy(deep=True) for frame in frames]
    result = build_feature_dataframe(
        target, temporal.iloc[::-1], weather.iloc[::-1]
    )
    assert result.shape == (3, 22)
    assert result.columns.tolist() == (
        target.columns.tolist() + temporal.columns[2:6].tolist()
        + weather.columns[1:].tolist() + temporal.columns[6:].tolist()
    )
    assert not result.duplicated(["cell_id", "reference_date"]).any()
    pd.testing.assert_frame_equal(result[target.columns], target)
    for column in temporal.columns[2:]:
        pd.testing.assert_series_equal(result[column], temporal[column])
    assert result["temp_mean_last_30d"].iloc[[0, 2]].tolist() == [2.0, 2.0]
    assert pd.isna(result["temp_mean_last_30d"].iloc[1])
    assert result["temp_mean_missing_days_last_30d"].tolist() == [0, 30, 0]
    assert set(result.columns) == set(target.columns) | set(temporal.columns) | set(weather.columns)
    assert not {"pipe_length_m", "hospital_count", "school_count", "_merge"} & set(result.columns)
    for frame, original in zip(frames, originals):
        pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_duplicate_keys_are_rejected(frames, position):
    inputs = list(frames)
    frame = inputs[position]
    inputs[position] = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(pd.errors.MergeError):
        build_feature_dataframe(*inputs)


@pytest.mark.parametrize("position,message", [
    (1, "Missing temporal feature matches"),
    (2, "Missing weather feature matches"),
])
def test_missing_matches_are_rejected(frames, position, message):
    inputs = list(frames)
    inputs[position] = inputs[position].iloc[1:].copy()
    with pytest.raises(ValueError, match=message):
        build_feature_dataframe(*inputs)
