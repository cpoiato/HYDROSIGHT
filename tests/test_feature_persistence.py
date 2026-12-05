"""Verify the Parquet and JSON persistence contract using test-only records."""
import json

import numpy as np
import pandas as pd
import pytest

from hydrosight.features.feature_engineering import save_feature_dataframe


@pytest.fixture
def artifacts():
    historical = pd.DataFrame({
        "cell_id": ["A", "B"],
        "reference_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        "target_6m": np.array([1, 0], dtype="int8"),
        "breaks_last_1m": np.array([0, 2], dtype="int64"),
        "temp_mean_last_30d": [-5.25, np.nan],
        "temp_mean_missing_days_last_30d": [0, 30],
    }, index=[10, 20])
    geographic = pd.DataFrame({
        "cell_id": ["A", "B"],
        "pipe_length_m": [150.01, 0.0],
        "hospital_count": [1, 0],
        "school_count": [0, 2],
    }, index=[4, 5])
    # Isolate serialization here; the integration test exercises the real
    # full-schema validation gate before writing any output.
    feature_checks = {"status": "PASS", "rows": 2, "target_positive": 1}
    geographic_checks = {"school": {"source_records": 2}}
    return historical, geographic, feature_checks, geographic_checks


def test_persistence_preserves_values_types_nulls_and_report(tmp_path, artifacts):
    historical, geographic, feature_checks, geographic_checks = artifacts
    original_historical = historical.copy(deep=True)
    original_geographic = geographic.copy(deep=True)
    directory = tmp_path / "nested" / "feature_engineering"
    paths = save_feature_dataframe(*artifacts, output_dir=directory)
    assert paths == {
        "features": directory / "features.parquet",
        "geographic_context": directory / "geographic_context.parquet",
        "validation_report": directory / "validation_report.json",
    }
    assert set(directory.iterdir()) == set(paths.values())
    pd.testing.assert_frame_equal(
        pd.read_parquet(paths["features"]),
        historical.reset_index(drop=True), check_exact=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(paths["geographic_context"]),
        geographic.reset_index(drop=True), check_exact=True,
    )
    assert json.loads(paths["validation_report"].read_text(encoding="utf-8")) == {
        "features": feature_checks, "geographic_context": geographic_checks,
    }
    pd.testing.assert_frame_equal(historical, original_historical)
    pd.testing.assert_frame_equal(geographic, original_geographic)


@pytest.mark.parametrize("report", [{}, {"status": "FAIL"}, {"status": "UNKNOWN"}])
def test_failed_validation_cannot_create_or_replace_outputs(tmp_path, artifacts, report):
    historical, geographic, _, geographic_checks = artifacts
    directory = tmp_path / "missing"
    with pytest.raises(ValueError, match="Only validated"):
        save_feature_dataframe(historical, geographic, report, geographic_checks, directory)
    assert not directory.exists()

    paths = save_feature_dataframe(*artifacts, output_dir=directory)
    before = {name: path.read_bytes() for name, path in paths.items()}
    with pytest.raises(ValueError, match="Only validated"):
        save_feature_dataframe(historical, geographic, report, geographic_checks, directory)
    assert {name: path.read_bytes() for name, path in paths.items()} == before


def test_repeated_persistence_is_byte_identical_in_same_environment(tmp_path, artifacts):
    paths = save_feature_dataframe(*artifacts, output_dir=tmp_path / "first")
    repeated = save_feature_dataframe(*artifacts, output_dir=tmp_path / "second")
    assert {name: path.read_bytes() for name, path in paths.items()} == {
        name: path.read_bytes() for name, path in repeated.items()
    }
