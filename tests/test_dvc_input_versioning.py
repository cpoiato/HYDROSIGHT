"""Regression tests for DVC-only boundary reads and explicit acquisition versioning."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hydrosight.preprocessing import hospitals, pipes, schools


@pytest.mark.parametrize("module,processor", [
    (pipes, pipes.process_pipes),
    (hospitals, hospitals.process_hospitals),
    (schools, schools.process_schools),
])
def test_preprocessing_requires_saved_boundary(monkeypatch, tmp_path, module, processor):
    monkeypatch.setattr(module, "load_saved_boundary", lambda: None)
    with pytest.raises(FileNotFoundError, match="dvc pull data/processed/calgary_boundary.geojson.dvc"):
        processor(tmp_path / "source.jsonl", output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.fixture
def acquisition(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "download_calgary_data.py"
    spec = importlib.util.spec_from_file_location("calgary_acquisition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "RAW", tmp_path / "data" / "raw")
    module.RAW.mkdir(parents=True)
    (tmp_path / "data" / "raw.dvc").touch()
    return module


def test_acquisition_requires_clean_raw_snapshot(acquisition, monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout=json.dumps({"data/raw.dvc": ["changed"]})))
    monkeypatch.setattr(acquisition.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="differ from the recorded DVC snapshot"):
        acquisition.require_clean_dvc_raw()
    assert run.call_args.args[0] == [sys.executable, "-m", "dvc", "status", "--json", "data/raw.dvc"]


def test_acquisition_versions_raw_without_publishing(acquisition, monkeypatch):
    run = Mock(return_value=SimpleNamespace(stdout="{}"))
    monkeypatch.setattr(acquisition.subprocess, "run", run)
    acquisition.require_clean_dvc_raw()
    acquisition.version_raw_data()
    assert run.call_count == 2
    assert run.call_args.args[0] == [sys.executable, "-m", "dvc", "add", "data/raw"]
    assert run.call_args.kwargs["check"] is True


def test_weather_calendar_detects_missing_and_duplicate_dates(acquisition):
    from datetime import date

    def row(day):
        return {"date": day, "temp_mean_c": 1, "temp_min_c": 0,
                "temp_max_c": 2, "precip_mm": None, "snow_cm": None}

    rows = [row("2027-01-01"), row("2027-01-02")]
    assert acquisition.validate_weather_calendar(rows, 2027, date(2027, 1, 3)) == "2027-01-02"
    with pytest.raises(ValueError, match="Duplicate"):
        acquisition.validate_weather_calendar(rows + rows[:1], 2027, date(2027, 1, 3))
    with pytest.raises(ValueError, match="Missing"):
        acquisition.validate_weather_calendar(rows[1:], 2027, date(2027, 1, 3))
    with pytest.raises(ValueError, match="Missing"):
        acquisition.validate_weather_calendar(rows, 2027, date(2028, 1, 1))


def test_acquisition_default_refresh_and_partial_does_not_replace_latest(acquisition, monkeypatch):
    reports = acquisition.ROOT / "reports"
    reports.mkdir()
    monkeypatch.setattr(acquisition, "REPORTS", reports)
    latest = reports / "latest_download_manifest.json"
    latest.write_text("previous successful report")
    monkeypatch.setattr(acquisition, "require_clean_dvc_raw", lambda: None)
    monkeypatch.setattr(acquisition, "download_socrata", lambda *args: {"status": "OK"})
    monkeypatch.setattr(acquisition, "download_arcgis", lambda *args: {"status": "OK"})
    weather = Mock(return_value={"status": "PARTIAL"})
    monkeypatch.setattr(acquisition, "download_weather", weather)
    version = Mock()
    monkeypatch.setattr(acquisition, "version_raw_data", version)
    monkeypatch.setattr(sys, "argv", ["download_calgary_data.py", "--version-dvc"])
    with pytest.raises(SystemExit):
        acquisition.main()
    assert latest.read_text() == "previous successful report"
    assert len(weather.call_args.args) == 1
    version.assert_not_called()
    dated = list(reports.glob("download_manifest_*.json"))
    assert len(dated) == 1
    assert json.loads(dated[0].read_text())["status"] == "PARTIAL"


def test_weather_default_end_year_is_acquisition_year(acquisition, monkeypatch):
    calls = []
    def fetch(url, query):
        calls.append(query["Year"])
        raise RuntimeError("network deliberately disabled in test")
    monkeypatch.setattr(acquisition, "fetch", fetch)
    result = acquisition.download_weather("20280101T010000Z", first_year=2027)
    assert calls == [2027, 2028]
    assert result["status"] == "PARTIAL"


def test_successful_combined_weather_has_hash_and_preserves_unknowns(acquisition, monkeypatch):
    import hashlib
    import csv

    payload = (
        "Date/Time,Mean Temp (°C),Min Temp (°C),Max Temp (°C),Total Precip (mm),Total Snow (cm)\n"
        "2028-01-01,1,0,2,,\n"
        "2028-01-02,2,1,3,0,0\n"
    ).encode("utf-8")
    monkeypatch.setattr(acquisition, "fetch", lambda *args: payload)
    result = acquisition.download_weather("20280103T010000Z", first_year=2028)
    assert result["status"] == "OK"
    combined = acquisition.ROOT / result["combined_file"]
    assert result["combined_sha256"] == hashlib.sha256(combined.read_bytes()).hexdigest()
    assert result["combined_bytes"] == combined.stat().st_size
    with combined.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[0]["precip_mm"] == rows[0]["snow_cm"] == ""
    assert rows[1]["precip_mm"] == "0.0"
