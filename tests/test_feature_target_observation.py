"""Regression tests for provisional target maturity and unchanged data outputs."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from hydrosight import source_snapshots
from hydrosight.features import feature_engineering as features
from hydrosight.modeling import config


@pytest.fixture
def inputs():
    grid = pd.DataFrame({"cell_id": ["CELL_500_500", "CELL_1000_500"]})
    history = pd.DataFrame({
        "cell_id": [grid.cell_id.iloc[0]] * 2,
        "month": pd.to_datetime(["2016-01-01", "2016-08-01"]),
        "break_count": [1, 2],
    })
    return grid, history


@pytest.mark.parametrize(
    "snapshot, horizon, cutoff, last_reference",
    [
        ("20161024T153107Z", 6, "2016-07", "2016-02"),  # Last observed event binds.
        ("20160724T153107Z", 6, "2016-06", "2016-01"),  # Snapshot binds.
        ("20161024T153107Z", 3, "2016-07", "2016-05"),  # Other existing horizon.
    ],
)
def test_target_parity_and_single_cutoff(inputs, monkeypatch, snapshot, horizon, cutoff, last_reference):
    grid, history = inputs
    locked = Mock(return_value=SimpleNamespace(snapshot_utc=snapshot))
    monkeypatch.setattr(source_snapshots, "locked_water_break_snapshot", locked)
    original = features.build_target_variable(grid, history, horizon)
    locked.reset_mock()
    evidence = {}
    result = features.build_target_variable(grid, history, horizon, observation_metadata=evidence)
    locked.assert_called_once_with(features.PROJECT_ROOT)
    pd.testing.assert_frame_equal(result, original, check_exact=True)
    assert not result.attrs
    assert result.reference_date.max().to_period("M") == pd.Period(last_reference, "M")
    assert evidence == {
        "horizon_months": horizon,
        "source_snapshot_utc": snapshot,
        "last_observed_month": "2016-08",
        "observation_end_month": cutoff,
        "last_valid_reference": last_reference,
        "coverage_status": "provisional",
        "cutoff_policy": "min(snapshot_month_minus_one, last_observed_month_minus_one)",
    }
    assert int(result[f"target_{horizon}m"].sum()) == 1
    assert len(result) == len(grid) * len(pd.period_range("2016-01", last_reference, freq="M"))


def test_main_persists_report_only_and_preserves_parquet(inputs, monkeypatch, tmp_path):
    grid, history = inputs
    locked = Mock(return_value=SimpleNamespace(snapshot_utc="20161024T153107Z"))
    monkeypatch.setattr(source_snapshots, "locked_water_break_snapshot", locked)
    sectors = grid.assign(pipe_length_m=[100.0, 200.0])
    diameter = grid.assign(**{config.NOTEBOOK13_DIAMETER: [100.0, 200.0]})
    dates = pd.date_range("2015-12-01", "2016-02-01", freq="D")
    weather = pd.DataFrame({
        "date": dates, "temp_mean_c": 0., "temp_min_c": -2., "temp_max_c": 2.,
        "precip_mm": 0., "snow_cm": 0.,
    })
    for column in ("temp_mean_c", "temp_min_c", "temp_max_c"):
        weather[f"{column}_available_date"] = dates
    monkeypatch.setattr(features, "load_spatial_grid", lambda: grid)
    monkeypatch.setattr(features, "load_sector_summary", lambda: sectors)
    monkeypatch.setattr(features, "load_sector_diameter", lambda: diameter)
    monkeypatch.setattr(features, "load_processed_data", lambda name: weather if name == "weather" else grid)
    monkeypatch.setattr(features, "assign_hospitals_to_grid", lambda *_: grid)
    monkeypatch.setattr(features, "assign_schools_to_grid", lambda *_: grid)
    monkeypatch.setattr(features.pd, "read_csv", lambda *_, **__: history)
    output = tmp_path / "canonical"
    result = features.main(output_dir=output)
    locked.assert_called_once_with(features.PROJECT_ROOT)
    assert result["feature_checks"]["predictor_columns"] == 22
    assert result["feature_checks"]["columns"] == 25
    assert tuple(result["features"].drop(columns=list(config.EXCLUDED_COLUMNS)).columns) == (
        *config.NOTEBOOK13_BASE_FEATURES, *config.SPATIAL_FEATURES, config.NOTEBOOK13_DIAMETER,
    )
    metadata = result["target_observation"]
    assert metadata["last_valid_reference"] == "2016-02"
    assert metadata["coverage_status"] == "provisional"
    assert metadata["source_snapshot_utc"] == "20161024T153107Z"

    # With and without metadata the exact same validated frames are serialized.
    previous = features.save_feature_dataframe(
        result["features"], result["geographic_context"],
        result["feature_checks"], result["geographic_checks"], tmp_path / "previous",
    )
    for key in ("features", "geographic_context"):
        new_path = output / previous[key].name
        assert new_path.read_bytes() == previous[key].read_bytes()
        pd.testing.assert_frame_equal(
            pd.read_parquet(new_path), pd.read_parquet(previous[key]), check_exact=True,
        )
    before = json.loads(previous["validation_report"].read_text())
    after = json.loads((output / "validation_report.json").read_text())
    assert after == {**before, "target_observation": metadata}
