"""Read-only checks for the data handoff before a manual operational fit."""
import hashlib
import json

import numpy as np
import pandas as pd
import yaml

from hydrosight.features import feature_engineering as features
from hydrosight.features.feature_engineering_v4 import BLOCKS, build_v4
from hydrosight.source_snapshots import SOURCE_KEYS, approved_sources

from . import config, data_preparation as data


def _same_values(actual, expected, name):
    """Align by sector and month, preserving original precision."""
    keys = list(config.ROW_KEY)
    left = actual.set_index(keys).sort_index()
    right = expected.set_index(keys).sort_index()
    if not left.index.equals(right.index) or any(
        not np.array_equal(left[c].to_numpy(), right[c].to_numpy()) for c in right
    ):
        raise ValueError(f"Mismatch against canonical {name}.")


def validate_inputs(v3, report, v4, history, weather, sectors, grid, *, snapshots, as_of):
    """Verify retrospective data as known at the run instant, without certifying coverage."""
    instant = pd.Timestamp(as_of)
    if pd.isna(instant) or instant.tzinfo is None or instant > pd.Timestamp.now(tz="UTC"):
        raise ValueError("Expected a timezone-aware, non-future run instant.")
    calendar = data.build_operational_calendar(v3, report)
    if set(snapshots) != set(SOURCE_KEYS):
        raise ValueError("Expected every selected input snapshot.")
    if calendar.source_snapshot_utc != snapshots["water_breaks"]:
        raise ValueError("Break snapshot differs from the feature report.")
    times = pd.to_datetime(list(snapshots.values()), format="%Y%m%dT%H%M%SZ", utc=True)
    if times.hasnans or (times > instant).any():
        raise ValueError("Source unavailable at the run instant.")
    snapshot = pd.to_datetime(calendar.source_snapshot_utc, format="%Y%m%dT%H%M%SZ")
    if calendar.last_observed_month > snapshot:
        raise ValueError("Break history extends past the source snapshot.")
    ids = features.select_pipe_sectors(sectors, grid)
    if len(ids) != config.EXPECTED_SECTORS or set(v3[config.SECTOR_ID]) != ids:
        raise ValueError("Panel differs from the eligible grid population.")
    data._validate_dataset(v4, "V4", months=calendar.months, expected_sectors=len(ids))
    columns = list(config.final_candidate_features(config.OPERATIONAL_CATBOOST))
    if [c for c in v4 if c not in config.EXCLUDED_COLUMNS] != columns:
        raise ValueError("Unexpected CatBoost predictor order.")
    values = v4[columns]
    if (any(dtype.kind not in "iuf" for dtype in values.dtypes)
            or values.isna().any().any() or not np.isfinite(values.to_numpy(dtype=float)).all()):
        raise ValueError("Expected finite numeric predictors.")

    history = data.validate_break_history(history)
    past = history.loc[history.month.ge(features.BREAK_HISTORY_FLOOR)]
    observation = {}
    targets = features.build_target_variable(
        grid, past, horizon_months=calendar.horizon_months, observation_metadata=observation
    )
    if any(report["target_observation"].get(k) != v for k, v in observation.items()):
        raise ValueError("Observation bounds differ from the locked break history.")
    eligible = targets.loc[targets.cell_id.isin(ids)]
    _same_values(v3, eligible, "six-month labels")
    keys = eligible[list(config.ROW_KEY)]
    _same_values(v3, features.build_temporal_features(past, keys), "past break counts")
    _same_values(v3, features.build_neighbor_features(past, keys, grid), "neighbor counts")
    climate = features.aggregate_weather_features(weather, calendar.months)
    _same_values(v3, keys.merge(climate, on=config.REFERENCE_DATE, validate="many_to_one"),
                 "weather availability")
    _same_values(v4, build_v4(v3, past), "inventory-free V4 panel")
    end = calendar.observation_end_month + pd.offsets.MonthEnd()
    return {
        "data_checks": "PASS", "as_of": instant.isoformat(), "snapshots": snapshots,
        "sectors": len(ids), "months": len(calendar.months), "rows": len(v4),
        "predictors": columns, "last_reference": calendar.last_valid_reference.date().isoformat(),
        "label_window_end": end.date().isoformat(), "horizon_months": calendar.horizon_months,
        "coverage_status": calendar.coverage_status, "training_authorized": False,
    }


def check_checkout():
    """Inspect only local, already materialized inputs. Never invoke DVC or MLflow."""
    root = features.PROJECT_ROOT
    pipeline = root / "data/pipeline"
    snapshots = approved_sources(root, verify_files=True)
    grid_path = root / "data/processed/spatial_grid.geojson"
    pin = yaml.safe_load(grid_path.with_suffix(".geojson.dvc").read_text())["outs"][0]
    if hashlib.md5(grid_path.read_bytes()).hexdigest() != pin["md5"]:
        raise ValueError("Active grid differs from its DVC selection.")
    grid = features.load_spatial_grid()
    manifest_path = grid_path.parent / "spatial_grid_manifest.json"
    lock = (root / "dvc.lock").read_bytes()
    deps = {r["path"]: r for r in yaml.safe_load(lock)["stages"]["break_history"]["deps"]}
    if (deps[grid_path.relative_to(root).as_posix()]["md5"] != pin["md5"]
            or deps[manifest_path.relative_to(root).as_posix()]["md5"]
            != hashlib.md5(manifest_path.read_bytes()).hexdigest()):
        raise ValueError("Grid version differs from the locked break history.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["cell_count"] != len(grid) or manifest["grid_size_meters"] != config.GRID_SIZE:
        raise ValueError("Grid manifest mismatch.")
    v3 = pipeline / "feature_engineering"
    v4 = pipeline / "feature_engineering_v4"
    report = json.loads((v3 / "validation_report.json").read_text())
    enriched = json.loads((v4 / "validation_report.json").read_text())
    summary = enriched["features"]
    if (enriched["target_observation"] != report["target_observation"]
            or summary.get("status") != "PASS" or summary.get("version") != "V4"
            or summary.get("inventory") is not False
            or summary.get("rows") != report["features"]["rows"]
            or summary.get("history_blocks") != {k: list(v) for k, v in BLOCKS.items()}
            or summary.get("history_start") != features.BREAK_HISTORY_FLOOR.date().isoformat()):
        raise ValueError("V4 validation report mismatch.")
    result = validate_inputs(
        pd.read_parquet(v3 / "features.parquet"),
        report,
        pd.read_parquet(v4 / "features.parquet"),
        pd.read_csv(pipeline / "break_history/breaks_by_sector_month.csv"),
        features.load_processed_data("weather"), features.load_sector_summary(), grid,
        snapshots={key: source.snapshot_utc for key, source in snapshots.items()},
        as_of=pd.Timestamp.now(tz="UTC"),
    )
    return dict(result, grid_version=manifest["active_version"],
                lock_sha256=hashlib.sha256(lock).hexdigest())


if __name__ == "__main__":
    print(json.dumps(check_checkout(), indent=2, allow_nan=False))
