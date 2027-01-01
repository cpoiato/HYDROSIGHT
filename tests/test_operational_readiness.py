"""Synthetic source replay for the read-only operational input gate."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from hydrosight import source_snapshots
from hydrosight.features import feature_engineering as features
from hydrosight.features.feature_engineering_v4 import build_v4
from hydrosight.modeling import config, readiness
from test_modeling_operational_calendar import panel_and_report
from test_source_snapshots import selected


@pytest.fixture
def inputs(monkeypatch, selected):
    stamp = source_snapshots.locked_water_break_snapshot(selected).snapshot_utc
    monkeypatch.setattr(config, "EXPECTED_SECTORS", 2)
    monkeypatch.setattr(features, "PROJECT_ROOT", selected)
    grid = pd.DataFrame({"cell_id": ["CELL_0_0", "CELL_500_0", "CELL_1000_0"]})
    sectors = grid.assign(pipe_length_m=[10, 12, 0], installation_year=1950)
    history = pd.DataFrame([
        ("CELL_0_0", "1999-12-01", 600), ("CELL_0_0", "2000-01-01", 2),
        ("CELL_500_0", "2015-12-01", 3), ("CELL_0_0", "2019-12-01", 1),
        ("CELL_500_0", "2020-01-01", 20),
    ], columns=["cell_id", "month", "break_count"])
    history["month"] = pd.to_datetime(history.month)
    weather = pd.DataFrame({"date": pd.date_range("2015-12-01", "2019-07-01"),
                            "precip_mm": 1., "snow_cm": 0.})
    for col, value in [("temp_min_c", -2.), ("temp_mean_c", 1.), ("temp_max_c", 3.)]:
        weather[col] = value
        weather[col + "_available_date"] = weather.date
    weather.loc[30, "temp_mean_c"] = 75.
    weather.loc[30, "temp_mean_c_available_date"] = pd.Timestamp("2016-01-01")
    observation = {}
    targets = features.build_target_variable(grid, history, observation_metadata=observation)
    targets = targets[targets.cell_id.isin(features.select_pipe_sectors(sectors, grid))]
    climate = features.aggregate_weather_features(weather, targets.reference_date.unique())
    v3 = features.build_feature_dataframe(targets, features.build_temporal_features(history, targets), climate)
    v3 = features.append_neighbor_features(v3, features.build_neighbor_features(history, targets, grid))
    v3[config.NOTEBOOK13_DIAMETER] = 50.
    _, report = panel_and_report(end="2019-07", sector_count=2)
    report["target_observation"] = observation
    report["features"].update(target_positive=int(v3.target_6m.sum()),
                              target_negative=int(v3.target_6m.eq(0).sum()))
    return dict(v3=v3, report=report, v4=build_v4(v3, history), history=history,
                weather=weather, sectors=sectors, grid=grid,
                snapshots={name: stamp for name in source_snapshots.SOURCE_KEYS},
                as_of="2026-10-27T00:00:00Z")


def test_calendar_and_point_in_time(inputs):
    report = readiness.validate_inputs(**inputs)
    assert report["last_reference"] == "2019-07-01"
    assert report["label_window_end"] == "2019-12-31"
    assert report["coverage_status"] == "provisional"
    assert not report["training_authorized"]
    assert report["sectors"] == 2 and len(report["predictors"]) == 23
    assert inputs["v4"].iloc[0].temp_mean_last_30d == 1
    assert inputs["v4"].iloc[0].breaks_121_192m == 2
    assert inputs["history"].iloc[0].break_count == 600


@pytest.mark.parametrize("case,reason", [
    ("duplicate", "unique"), ("missing", "same eligible"), ("grid", "eligible grid"),
    ("future", "unavailable"), ("order", "predictor order"), ("nan", "finite"),
    ("label", "six-month labels"), ("lag", "past break counts"),
    ("weather", "weather availability"), ("v4", "V4 panel"),
    ("late", "Observation bounds"), ("snapshot", "snapshot differs"),
])
def test_invalid_inputs_stop_before_model_access(inputs, case, reason):
    v3, v4 = inputs["v3"], inputs["v4"]
    if case == "duplicate":
        inputs["v4"] = pd.concat([v4, v4.iloc[:1]])
    elif case == "missing":
        inputs["v4"] = v4.iloc[1:]
    elif case == "grid":
        inputs["sectors"]["pipe_length_m"] = [0, 1, 1]
    elif case == "future":
        inputs["snapshots"]["weather_recent"] = "20261028T000000Z"
    elif case == "order":
        inputs["v4"] = v4.iloc[:, ::-1]
    elif case == "nan":
        v4.loc[0, "temp_mean_last_30d"] = np.nan
    elif case == "label":
        v3["target_6m"] = np.roll(v3.target_6m, 1)
    elif case == "lag":
        v3.loc[0, "breaks_last_1m"] += 1
    elif case == "weather":
        inputs["weather"].loc[30, "temp_mean_c_available_date"] = pd.Timestamp("2015-12-31")
    elif case == "v4":
        v4.loc[0, "breaks_121_192m"] += 1
    elif case == "late":
        inputs["history"] = inputs["history"].iloc[:-1]
    elif case == "snapshot":
        inputs["snapshots"]["water_breaks"] = "20200119T120000Z"
    with pytest.raises(ValueError, match=reason):
        readiness.validate_inputs(**inputs)


def test_disposable_checkout(inputs, selected, monkeypatch):
    import geopandas as gpd
    import yaml
    from hydrosight.features import feature_engineering_v4

    for name, pin in source_snapshots.approved_sources(selected).items():
        pin.path.parent.mkdir(parents=True, exist_ok=True)
        pin.path.write_bytes(name.encode())
    pipeline = selected / "data/pipeline"
    grid_dir = selected / "data/processed"
    grid_dir.mkdir()
    monkeypatch.setattr(features, "OUTPUT_DIR", grid_dir)
    monkeypatch.setattr(features, "PIPELINE_DIR", pipeline / "preprocessed")
    grid = gpd.GeoDataFrame(inputs["grid"], geometry=gpd.points_from_xy([0, 1, 2], [0, 0, 0]),
                            crs="EPSG:4326")
    path = grid_dir / "spatial_grid.geojson"
    grid.to_file(path, driver="GeoJSON")
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    (grid_dir / "spatial_grid.geojson.dvc").write_text(json.dumps({"outs": [{"md5": digest}]}))
    (grid_dir / "spatial_grid_manifest.json").write_text(json.dumps({
        "active_version": "test", "cell_count": len(grid), "grid_size_meters": 500}))
    lock_path = selected / "dvc.lock"
    metadata = yaml.safe_load(lock_path.read_text())
    metadata["stages"]["break_history"] = {"deps": [
        {"path": file.relative_to(selected).as_posix(),
         "md5": hashlib.md5(file.read_bytes()).hexdigest()}
        for file in (path, grid_dir / "spatial_grid_manifest.json")
    ]}
    lock_path.write_text(yaml.safe_dump(metadata))
    for name in ("preprocessed", "spatial_relationships", "break_history", "feature_engineering"):
        (pipeline / name).mkdir(parents=True)
    inputs["history"].to_csv(pipeline / "break_history/breaks_by_sector_month.csv", index=False)
    inputs["weather"].to_json(pipeline / "preprocessed/weather.jsonl", orient="records",
                              lines=True, date_format="iso")
    inputs["sectors"].to_json(pipeline / "spatial_relationships/sector_summary.jsonl",
                              orient="records", lines=True)
    inputs["v3"].to_parquet(pipeline / "feature_engineering/features.parquet", index=False)
    (pipeline / "feature_engineering/validation_report.json").write_text(json.dumps(inputs["report"]))
    feature_engineering_v4.main(pipeline)
    lock = (selected / "dvc.lock").read_bytes()
    result = readiness.check_checkout()
    assert result["grid_version"] == "test" and result["data_checks"] == "PASS"
    assert lock == (selected / "dvc.lock").read_bytes()
    report_path = pipeline / "feature_engineering_v4/validation_report.json"
    report = json.loads(report_path.read_text())
    report["features"]["inventory"] = True
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="V4 validation report"):
        readiness.check_checkout()
    (grid_dir / "spatial_grid_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Grid version"):
        readiness.check_checkout()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Active grid"):
        readiness.check_checkout()
