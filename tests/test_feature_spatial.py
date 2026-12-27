"""Canonical sector population tests; synthetic records exist only in tests."""
import ast
import inspect
from unittest.mock import patch

import pandas as pd
import pytest

from hydrosight.features import feature_engineering as features


@pytest.fixture
def sectors():
    return pd.DataFrame({
        "cell_id": ["B", "C", "A"],
        "pipe_length_m": [0.0, 0.01, 150.0],
        "observed_breaks_2016_2025": [100, 0, 1],
    })


@pytest.fixture
def grid():
    return pd.DataFrame({"cell_id": ["A", "B", "C"]})


def test_only_positive_length_selects_sectors(sectors, grid):
    original = sectors.copy(deep=True)
    assert features.select_pipe_sectors(sectors, grid) == {"A", "C"}
    pd.testing.assert_frame_equal(sectors, original)


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf"), "bad"])
def test_invalid_lengths_rejected(sectors, grid, invalid):
    sectors["pipe_length_m"] = sectors["pipe_length_m"].astype(object)
    sectors.loc[0, "pipe_length_m"] = invalid
    with pytest.raises(ValueError):
        features.select_pipe_sectors(sectors, grid)


@pytest.mark.parametrize("ids", [["B", "B", "A"], ["B", "D", "A"], ["B", None, "A"]])
def test_invalid_identifiers_rejected(sectors, grid, ids):
    sectors["cell_id"] = ids
    with pytest.raises(ValueError):
        features.select_pipe_sectors(sectors, grid)


def test_empty_pipe_population_rejected(sectors, grid):
    sectors["pipe_length_m"] = 0
    with pytest.raises(ValueError, match="No sectors"):
        features.select_pipe_sectors(sectors, grid)


def test_main_uses_same_population_for_baseline_and_temporal_targets(sectors, grid, tmp_path):
    ids = {"A": "CELL_500_500", "B": "CELL_1000_500", "C": "CELL_1500_500"}
    sectors = sectors.assign(cell_id=sectors["cell_id"].map(ids))
    grid = grid.assign(cell_id=grid["cell_id"].map(ids))
    history = pd.DataFrame({
        "cell_id": ["CELL_500_500", "CELL_1000_500", "CELL_1500_500"],
        "month": pd.to_datetime(["2023-12-01"] * 3),
        "break_count": [1, 2, 3],
    })
    targets = pd.DataFrame({
        "cell_id": ["CELL_500_500", "CELL_1000_500", "CELL_1500_500"],
        "reference_date": pd.to_datetime(["2024-01-01"] * 3),
        "target_6m": [1, 0, 1],
    })

    def load(dataset):
        assert dataset in {"hospitals", "schools", "weather"}, dataset
        return pd.DataFrame()

    diameter = pd.DataFrame({
        "cell_id": [
            "CELL_500_500",
            "CELL_1000_500",
            "CELL_1500_500",
        ],
        features.DIAMETER: [150.0, 0.0, 0.0],
    })

    with (
        patch.object(features, "load_spatial_grid", return_value=grid),
        patch.object(features, "load_sector_summary", return_value=sectors) as read_summary,
        patch.object(features, "load_processed_data", side_effect=load),
        patch.object(features, "assign_hospitals_to_grid", return_value=pd.DataFrame({"cell_id": ["CELL_500_500"]})),
        patch.object(features, "assign_schools_to_grid", return_value=pd.DataFrame({"cell_id": ["CELL_1500_500"]})),
        patch.object(
            features, "aggregate_weather_features",
            return_value=pd.DataFrame({
                "reference_date": pd.to_datetime(["2024-01-01"]),
                "temp_mean_last_30d": [2.0],
                "temp_min_last_30d": [-5.0],
                "temp_max_last_30d": [8.0],
                "freeze_thaw_days_last_30d": [4],
                "precip_mm_last_30d": [10.0],
                "snow_cm_last_30d": [5.0],
                "temp_mean_missing_days_last_30d": [0],
                "temp_min_missing_days_last_30d": [0],
                "temp_max_missing_days_last_30d": [0],
                "freeze_thaw_missing_days_last_30d": [0],
                "precip_missing_days_last_30d": [0],
                "snow_missing_days_last_30d": [0],
            }),
        ) as weather,
        patch.object(features, "print_weather_summary"),
        patch.object(features.pd, "read_csv", return_value=history),
        patch.object(features, "print_historical_baseline") as baseline,
        patch.object(features, "build_target_variable", return_value=targets),
        patch.object(features, "build_temporal_features", wraps=features.build_temporal_features) as temporal,
        patch.object(
            features,
            "load_sector_diameter",
            return_value=diameter,
        ) as read_diameter,
    ):
        result = features.main(output_dir=tmp_path)

    read_summary.assert_called_once_with()
    read_diameter.assert_called_once_with()
    assert result["pipe_sector_ids"] == {"CELL_500_500", "CELL_1500_500"}
    pd.testing.assert_frame_equal(result["target"], targets.loc[[0, 2]])
    assert result["temporal_checks"]["rows"] == 2
    # Geographic context is sorted lexicographically by cell_id.
    assert result["geographic_context"]["cell_id"].tolist() == ["CELL_1000_500", "CELL_1500_500", "CELL_500_500"]
    assert result["geographic_context"]["hospital_count"].tolist() == [0, 0, 1]
    assert result["geographic_context"]["school_count"].tolist() == [0, 1, 0]
    assert not {"pipe_length_m", "hospital_count", "school_count"} & set(result["target"].columns)
    assert not {"pipe_length_m", "hospital_count", "school_count"} & set(result["temporal"].columns)
    assert baseline.call_args.args[1] == {"CELL_500_500", "CELL_1500_500"}
    selected_targets = temporal.call_args_list[0].args[1]
    pd.testing.assert_frame_equal(selected_targets, targets.loc[[0, 2]])
    assert result["features"]["cell_id"].tolist() == ["CELL_500_500", "CELL_1500_500"]
    assert result["features"]["temp_mean_last_30d"].tolist() == [2.0, 2.0]
    assert result["features"]["target_6m"].tolist() == [1, 1]
    assert not {"pipe_length_m", "hospital_count", "school_count", "_merge"} & set(result["features"].columns)
    assert result["features"]["neighbor_breaks_last_12m"].tolist() == [2, 2]
    assert result["features"]["neighbor_breaks_last_60m"].tolist() == [2, 2]
    checks = result["feature_checks"]
    assert checks["status"] == "PASS"
    assert checks["rows"] == 2
    assert checks["columns"] == 25
    assert checks["predictor_columns"] == 22

    assert result["features"].columns[-6:].tolist() == [
        "breaks_last_24m",
        "breaks_last_36m",
        "breaks_last_60m",
        "neighbor_breaks_last_12m",
        "neighbor_breaks_last_60m",
        features.DIAMETER,
    ]

    assert result["features"][features.DIAMETER].tolist() == [
        150.0, 0.0
    ]

    assert checks["unique_sectors"] == 2
    assert checks["reference_dates"] == 1
    assert checks["duplicate_keys"] == 0
    assert checks["target_positive"] == 2
    assert checks["target_negative"] == 0
    assert checks["temporal_missing_values"] == 0
    assert len(checks["weather_missing_values"]) == 6
    assert all(value == 0 for value in checks["weather_missing_values"].values())
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "features.parquet"),
        result["features"].reset_index(drop=True),
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "geographic_context.parquet"),
        result["geographic_context"].reset_index(drop=True),
        check_exact=True,
    )

    import json
    assert json.loads((tmp_path / "validation_report.json").read_text(encoding="utf-8")) == {
        "features": checks,
        "geographic_context": result["geographic_checks"],
    }
    weather.assert_called_once()
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(weather.call_args.args[1]),
        pd.DatetimeIndex(selected_targets["reference_date"].unique()),
    )


def test_feature_module_does_not_recompute_pipe_geometry():
    tree = ast.parse(inspect.getsource(features))
    prohibited = {"assign_pipes_to_grid", "aggregate_pipe_features"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not prohibited.intersection(alias.name for alias in node.names)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else None
            )
            assert name not in prohibited


def test_geographic_context_keeps_every_sector_and_counts_distinct_memberships(sectors):
    # One hospital matches two cells, one duplicate pair, one outside.
    hospitals = pd.DataFrame({"cell_id": ["A", "B", "B", None]}, index=[0, 0, 0, 1])
    schools = pd.DataFrame({"cell_id": ["C", "C", None]}, index=[0, 1, 2])
    result, diagnostics = features.aggregate_geographic_features(sectors, hospitals, schools)
    assert result["cell_id"].tolist() == ["A", "B", "C"]
    assert result["pipe_length_m"].tolist() == [150.0, 0.0, 0.01]
    assert result["hospital_count"].tolist() == [1, 1, 0]
    assert result["school_count"].tolist() == [0, 0, 2]
    assert diagnostics["hospital"] == {
        "source_records": 2, "assigned_records": 1, "unassigned_records": 1,
        "multi_sector_records": 1, "sector_memberships": 2, "sectors_with_service": 2,
    }
    assert diagnostics["school"]["unassigned_records"] == 1
    assert diagnostics["school"]["sector_memberships"] == 2
    assert set(result.columns) == {"cell_id", "pipe_length_m", "hospital_count", "school_count"}


def test_geographic_context_rejects_unknown_sector(sectors):
    hospitals = pd.DataFrame({"cell_id": ["unknown"]})
    schools = pd.DataFrame({"cell_id": ["A"]})
    with pytest.raises(ValueError, match="Unknown sector"):
        features.aggregate_geographic_features(sectors, hospitals, schools)


def test_services_use_geometry_not_dataframe_index():
    import geopandas as gpd
    from shapely.geometry import box, Point, mapping

    grid = gpd.GeoDataFrame(
        {"cell_id": ["A", "B"]},
        geometry=[box(-114.1, 51.0, -114.0, 51.1), box(-114.0, 51.0, -113.9, 51.1)],
        crs="EPSG:4326",
    )
    source = pd.DataFrame({
        "features": [
            {"type": "Feature", "geometry": mapping(Point(-114.05, 51.05)), "properties": {}},
            {"type": "Feature", "geometry": mapping(Point(-114.0, 51.05)), "properties": {}},
            {"type": "Feature", "geometry": mapping(Point(-113.8, 51.05)), "properties": {}},
        ],
    }, index=[10, 10, 20])
    hospitals = features.assign_hospitals_to_grid(source, grid)
    schools = features.assign_schools_to_grid(source, grid)
    assert set(hospitals.loc[0:0, "cell_id"]) == {"A"}
    assert set(hospitals.loc[1:1, "cell_id"]) == {"A", "B"}
    assert pd.isna(hospitals.loc[2, "cell_id"])
    pd.testing.assert_series_equal(hospitals["cell_id"], schools["cell_id"])
    assert source.index.tolist() == [10, 10, 20]


def test_empty_service_snapshot_fails():
    import geopandas as gpd
    with pytest.raises(ValueError, match="No essential service"):
        features.assign_hospitals_to_grid(pd.DataFrame(), gpd.GeoDataFrame())
