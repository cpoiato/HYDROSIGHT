"""Point-in-time weather feature tests using test-only records."""
import numpy as np
import pandas as pd
import pytest

from hydrosight.features.feature_engineering import aggregate_weather_features


@pytest.fixture
def weather():
    dates = pd.date_range("2015-12-01", "2016-02-03")
    df = pd.DataFrame({
        "date": dates,
        "station_id": "test",
        "temp_mean_c": 1.0,
        "temp_min_c": -2.0,
        "temp_max_c": 4.0,
        "precip_mm": 2.0,
        "snow_cm": 1.0,
    })
    for column in ("temp_mean_c", "temp_min_c", "temp_max_c"):
        df[f"{column}_available_date"] = dates
    return df


def aggregate(weather, reference="2016-01-01"):
    return aggregate_weather_features(weather, [reference]).iloc[0]


def test_exact_30_day_window_across_year_boundary(weather):
    # December 2–31; neither December 1 nor January 1 is included.
    weather.loc[weather.date.isin(pd.to_datetime(["2015-12-01", "2016-01-01"])),
                ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]] = 999
    original = weather.copy(deep=True)
    result = aggregate(weather)
    assert result.temp_mean_last_30d == 1
    assert result.temp_min_last_30d == -2
    assert result.temp_max_last_30d == 4
    assert result.freeze_thaw_days_last_30d == 30
    assert result.precip_mm_last_30d == 60
    assert result.snow_cm_last_30d == 30
    pd.testing.assert_frame_equal(weather, original)


def test_temperature_availability_strictly_before_reference(weather):
    day = weather.date.eq("2015-12-31")
    weather.loc[day, "temp_mean_c"] = 99
    weather.loc[day, "temp_mean_c_available_date"] = pd.Timestamp("2016-01-01")
    weather.loc[day, "temp_min_c"] = -99
    weather.loc[day, "temp_min_c_available_date"] = pd.Timestamp("2016-01-02")
    result = aggregate(weather)
    assert result.temp_mean_last_30d == 1
    assert result.temp_min_last_30d == -2
    assert result.temp_mean_missing_days_last_30d == 1
    assert result.temp_min_missing_days_last_30d == 1
    assert result.temp_max_missing_days_last_30d == 0
    assert result.freeze_thaw_days_last_30d == 29
    assert result.freeze_thaw_missing_days_last_30d == 1
    # An estimate available on the previous day is eligible.
    weather.loc[day, "temp_mean_c_available_date"] = pd.Timestamp("2015-12-31")
    assert aggregate(weather).temp_mean_last_30d == pytest.approx((29 + 99) / 30)


def test_freeze_thaw_requires_strict_signs_and_both_values(weather):
    weather.loc[weather.date.eq("2015-12-03"), "temp_min_c"] = 0
    weather.loc[weather.date.eq("2015-12-04"), "temp_max_c"] = 0
    weather.loc[weather.date.eq("2015-12-05"), "temp_max_c_available_date"] = pd.Timestamp("2016-01-02")
    result = aggregate(weather)
    assert result.freeze_thaw_days_last_30d == 27
    assert result.freeze_thaw_missing_days_last_30d == 1


def test_missing_calendar_days_and_unknown_measurements(weather):
    weather = weather.loc[~weather.date.eq("2015-12-03")].copy()
    weather.loc[weather.date.eq("2015-12-04"), "precip_mm"] = np.nan
    weather.loc[weather.date.eq("2015-12-05"), "snow_cm"] = np.nan
    result = aggregate(weather)
    assert result.precip_mm_last_30d == 56
    assert result.snow_cm_last_30d == 28
    assert result.precip_missing_days_last_30d == 2
    assert result.snow_missing_days_last_30d == 2
    assert result.temp_mean_missing_days_last_30d == 1
    assert result.freeze_thaw_missing_days_last_30d == 1


def test_all_unknown_is_not_zero(weather):
    columns = ["temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"]
    weather[columns] = np.nan
    for column in columns[:3]:
        weather[f"{column}_available_date"] = pd.NaT
    result = aggregate(weather)
    for key in ("temp_mean_last_30d", "temp_min_last_30d", "temp_max_last_30d",
                "freeze_thaw_days_last_30d", "precip_mm_last_30d", "snow_cm_last_30d"):
        assert pd.isna(result[key])
    assert all(result[key] == 30 for key in result.index if key.endswith("_missing_days_last_30d"))


def test_observed_zero_is_not_missing(weather):
    weather["precip_mm"] = 0.0
    weather["snow_cm"] = 0.0
    result = aggregate(weather)
    assert result.precip_mm_last_30d == result.snow_cm_last_30d == 0
    assert result.precip_missing_days_last_30d == result.snow_missing_days_last_30d == 0


def test_reference_keys_are_unique_sorted_and_not_limited_to_2025(weather):
    result = aggregate_weather_features(
        weather.sample(frac=1, random_state=42),
        ["2016-02-01", "2016-01-01", "2016-02-01", "2026-02-01"],
    )
    assert result.reference_date.tolist() == list(pd.to_datetime(
        ["2016-01-01", "2016-02-01", "2026-02-01"]))
    assert result.iloc[-1].precip_missing_days_last_30d == 30


def test_rejects_duplicate_weather_dates(weather):
    with pytest.raises(ValueError, match="unique"):
        aggregate(pd.concat([weather, weather.iloc[[0]]], ignore_index=True))


def test_rejects_missing_availability_column(weather):
    with pytest.raises(ValueError, match="Missing weather columns"):
        aggregate(weather.drop(columns="temp_min_c_available_date"))


@pytest.mark.parametrize("bad_date", [pd.NaT, pd.Timestamp("2015-11-30")])
def test_rejects_invalid_temperature_availability(weather, bad_date):
    weather.loc[0, "temp_mean_c_available_date"] = bad_date
    with pytest.raises(ValueError, match="Invalid temperature availability"):
        aggregate(weather)


def test_serialized_jsonl_dates_are_supported(weather, tmp_path):
    path = tmp_path / "weather.jsonl"
    weather.to_json(path, orient="records", lines=True, date_format="iso")
    expected = aggregate(weather)
    actual = aggregate(pd.read_json(path, lines=True))
    pd.testing.assert_series_equal(actual, expected)
