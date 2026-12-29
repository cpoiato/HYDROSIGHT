"""Execute independent EDA cleaning cells on test-only records."""
from pathlib import Path
import json
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from hydrosight.preprocessing import hospitals, pipes, schools, water_breaks

NOTEBOOKS = Path(__file__).resolve().parents[1] / "src/hydrosight/eda/notebooks"


def run_cells(notebook, markers, namespace):
    data = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"]
    for marker in markers:
        matches = [code for code in cells if marker in code]
        assert len(matches) == 1, (notebook, marker, len(matches))
        exec(compile(matches[0], notebook, "exec"), namespace)
    return namespace


@pytest.fixture
def boundary():
    return gpd.GeoDataFrame(geometry=[box(-114.2, 51, -114, 51.2)], crs="EPSG:4326")


def context(df, boundary=None, **extra):
    return {"df": df.copy(deep=True), "calgary_boundary": boundary,
            "pd": pd, "np": np, "gpd": gpd, "json": json, "display": lambda *args: None, **extra}


def test_break_cleaning_cells_match_module_with_optional_fields(tmp_path):
    rows = [
        {"break_date": "1982-01-01", "break_type": "A", "status": "ACTIVE",
         "point": {"coordinates": [-114.1, 51.0]}, "optional": None},
        {"break_date": "2022-01-01", "break_type": "A", "status": "ACTIVE",
         "point": {"coordinates": [-114.1, 51.0]}, "optional": None},
        {"break_date": "2022-01-01", "break_type": "A", "status": "ACTIVE",
         "point": {"coordinates": [-114.1, 51.0]}, "optional": "other"},
        {"break_date": "2022-01-02", "break_type": None, "status": "ACTIVE",
         "point": {"coordinates": [-114.1, 51.0]}, "optional": "available"},
    ]
    df = pd.DataFrame(rows)
    from types import SimpleNamespace
    source = tmp_path / "breaks.jsonl"
    df.to_json(source, orient="records", lines=True)
    ns = run_cells("01_eda_water_breaks.ipynb",
                   ["source_file = approved", 'point_coordinates = df["point"].map(', "DUPLICATE_COLUMNS = ["],
                   context(df, approved={"water_breaks": SimpleNamespace(
                       path=source, snapshot_utc="20261024T153107Z")}))
    expected, summary = water_breaks.clean_water_breaks(df)
    pd.testing.assert_frame_equal(ns["df_clean"], expected)
    assert ns["df_clean"].break_date.min() == pd.Timestamp("1982-01-01")
    assert ns["missing_removed"] == summary["incomplete_removed"]
    assert ns["duplicate_excess"] == summary["probable_duplicates_removed"]


@pytest.mark.parametrize("year", [2026, 2029])
def test_pipe_cleaning_cells_match_module_for_snapshot_year(boundary, year):
    def pipe(identifier, x1, x2, diameter=100, installed=2000, status="ACTIVE"):
        return {"globalid": identifier, "diam": diameter, "year": installed,
                "status_ind": status, "length": 100.0, "material": "PVC", "p_zone": None,
                "multilinestring": {"type": "MultiLineString",
                                    "coordinates": [[[x1, 51.1], [x2, 51.1]]]}}
    df = pd.DataFrame([
        pipe("inside", -114.15, -114.12),
        pipe("partial", -114.24, -114.12),
        pipe("outside", -114.5, -114.4),
        pipe("zero", -114.15, -114.12, diameter=0),
        pipe("planned", -114.15, -114.12, installed=2029, status="PLANNED"),
        pipe("inactive", -114.15, -114.12, status="INACTIVE"),
    ])
    ns = run_cells("02_eda_pipes.ipynb", [
        "# Replace missing pressure zones", "# Convert GeoJSON MultiLineString",
        "# Classify pipe locations", "# Identify pipes requiring geographic review",
        "# Project geometries to a metric coordinate system", "# Preserve the original dataset and exclude external pipes",
        "# Calculate geometric lengths in meters", "# Remove pipes with zero or negative diameters",
        "# Exclude only future planned pipes",
    ], context(df, boundary, snapshot_year=year))
    expected, _ = pipes.clean_pipes(df, boundary, snapshot_year=year)
    pd.testing.assert_frame_equal(ns["df_clean"], expected)


def feature(identifier, x, name="Facility", address="Address"):
    return {"type": "Feature", "id": identifier,
            "geometry": {"type": "Point", "coordinates": [x, 51.1]},
            "properties": {"NAME": name, "ADDRESS": address, "CITY": "Test city"}}


def test_hospital_cells_and_diagnostics_match_module(boundary):
    df = pd.DataFrame({"features": [
        feature(1, -114.1), json.dumps(feature(1, -114.1)),
        feature(2, -114.5, name=None),
    ]}, index=[2, 8, 12])
    ns = run_cells("04_eda_hospitals.ipynb", [
        "# Convert GeoJSON Point", "# Classify hospital locations",
        "# Check duplicate hospital locations and identifiers", "df_clean = df.copy()",
    ], context(df, boundary))
    expected, summary = hospitals.clean_hospitals(df, boundary)
    pd.testing.assert_frame_equal(ns["df_clean"], expected)
    for field, name in [("hospital_ids", "duplicate_feature_ids"),
                        ("hospital_names", "duplicate_hospital_names"),
                        ("hospital_coordinates", "duplicate_geographic_locations")]:
        assert int(ns[field].duplicated().sum()) == summary[name]


def test_school_cells_and_diagnostics_match_module(boundary):
    df = pd.DataFrame({"features": [
        feature(1, -114.1), json.dumps(feature(2, -114.1)),
        json.dumps(feature(1, -114.12)), feature(4, -114.5, name=None),
    ]}, index=[4, 9, 12, 20])
    ns = run_cells("5_eda_schools.ipynb", [
        "# Convert GeoJSON Point", "# Classify school locations",
        "# Extract metadata from every feature", "# Consolidate records sharing",
        "df_clean = schools_clean.copy()",
    ], context(df, boundary))
    expected, summary = schools.clean_schools(df, boundary)
    pd.testing.assert_frame_equal(ns["df_clean"], expected)
    assert len(ns["duplicates_by_id"]) == summary["records_with_duplicate_feature_ids"]
    assert len(ns["duplicates_by_name_address"]) == summary["records_with_duplicate_name_address"]


@pytest.mark.parametrize("cleaner", [hospitals.clean_hospitals, schools.clean_schools, pipes.clean_pipes])
def test_invalid_boundaries_are_rejected_before_processing(cleaner):
    invalid = gpd.GeoDataFrame(geometry=[box(-114.2, 51, -114, 51.2)])
    kwargs = {"snapshot_year": 2026} if cleaner is pipes.clean_pipes else {}
    with pytest.raises(ValueError, match="no CRS"):
        cleaner(pd.DataFrame(), invalid, **kwargs)


def test_school_export_is_jsonl_and_preserves_original_features(tmp_path, boundary):
    source = tmp_path / "schools.geojson"
    original = feature(1, -114.1)
    source.write_text(json.dumps({"type": "FeatureCollection", "features": [original]}))
    with patch.object(schools, "load_saved_boundary", return_value=boundary):
        output = schools.process_schools(source, output_dir=tmp_path / "out")
    assert output.suffix == ".jsonl"
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["features"] == original
    assert rows[0]["geometry"]["type"] == "Point"
    assert rows[0]["boundary_status"] == "inside"


def test_pipe_processing_uses_date_of_source_filename(tmp_path, boundary):
    source = tmp_path / "public_water_mains_20291024T153107Z.jsonl"
    pd.DataFrame([{"globalid":"planned", "diam":100, "year":2029,
                   "status_ind":"PLANNED", "length":100.0, "material":"PVC", "p_zone":None,
                   "multilinestring":{"type":"MultiLineString",
                                      "coordinates":[[[-114.15,51.1],[-114.12,51.1]]]}}]
                 ).to_json(source, lines=True, orient="records")
    with patch.object(pipes, "load_saved_boundary", return_value=boundary):
        output = pipes.process_pipes(source, output_dir=tmp_path / "out")
    result = pd.read_json(output, lines=True)
    assert result["globalid"].tolist() == ["planned"]
    assert result["p_zone"].tolist() == ["Undefined"]
