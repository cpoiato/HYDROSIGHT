"""Source selection and acquisition integrity tests; no network or production fixtures."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from hydrosight.source_snapshots import approved_sources, locked_water_break_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_committed_selection_resolves_dated_reports():
    # This contract must remain valid when a future snapshot is approved.
    sources = approved_sources(ROOT)
    assert set(sources) == {
        "water_breaks", "pipes", "weather_historical", "weather_recent",
        "hospitals", "schools",
    }
    assert all(source.records > 0 and source.manifest.is_file()
               for source in sources.values())


@pytest.fixture
def selected(tmp_path):
    # Fully isolated acquisition metadata, only for automated tests.
    stamp = "20261024T153107Z"
    history_stamp = "20261026T180018Z"
    recent = {
        "water_breaks": ("water_breaks", "water_main_breaks", ".jsonl"),
        "pipes": ("pipes", "public_water_mains", ".jsonl"),
        "hospitals": ("hospitals", "hospitals", ".geojson"),
        "schools": ("schools", "schools", ".geojson"),
    }
    paths = {}
    report = {"snapshot": stamp, "errors": {}, "sources": {}}
    for key, (directory, basename, extension) in recent.items():
        path = f"data/raw/{directory}/{basename}_{stamp}{extension}"
        paths[key] = path
        payload = key.encode()
        report["sources"][key] = {
            "status": "OK", "filename": path, "records": 1,
            "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
            "snapshot_utc": stamp,
        }
    paths["weather_recent"] = f"data/raw/weather/daily_weather_calgary_2010_2026_{stamp}.csv"
    paths["weather_historical"] = f"data/raw/weather/daily_weather_calgary_1960_2009_{history_stamp}.csv"
    report["sources"]["weather"] = {
        "status": "OK", "combined_file": paths["weather_recent"], "records": 1,
    }
    historical = {"snapshot": history_stamp, "errors": {}, "sources": {
        "weather_history": {"status": "OK", "combined_file": paths["weather_historical"], "records": 1}
    }}
    reports = tmp_path / "reports"
    reports.mkdir()
    report_paths = [
        f"reports/download_manifest_{stamp}.json",
        f"reports/download_weather_history_{history_stamp}.json",
    ]
    for name, obj in zip(report_paths, (report, historical)):
        (tmp_path / name).write_text(json.dumps(obj))
    cmd = "PYTHONPATH=src python -m hydrosight.main preprocess " + " ".join(
        "--" + key.replace("_", "-") + " " + path for key, path in paths.items()
    )
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump({"stages": {
        "preprocess": {"cmd": cmd, "deps": list(paths.values()) + report_paths}
    }}))
    deps = [{"path": path, "md5": hashlib.md5(key.encode()).hexdigest(), "size": len(key.encode())}
            for key, path in paths.items()]
    (tmp_path / "dvc.lock").write_text(yaml.safe_dump({"stages": {"preprocess": {"deps": deps}}}))
    return tmp_path


def test_latest_manifest_is_not_used(selected):
    (selected / "reports/latest_download_manifest.json").write_text('{"errors":{"water_breaks":"failed"}}')
    assert approved_sources(selected)["water_breaks"].snapshot_utc == "20261024T153107Z"


def test_rejects_unapproved_path(selected):
    path = selected / "dvc.yaml"
    text = path.read_text().replace("water_main_breaks_20261024T153107Z.jsonl", "water_main_breaks_20261130T000000Z.jsonl")
    path.write_text(text)
    with pytest.raises(ValueError, match="one successful dated acquisition report"):
        approved_sources(selected)


def test_rejects_partial_report(selected):
    report = selected / "reports/download_manifest_20261024T153107Z.json"
    obj = json.loads(report.read_text())
    obj["sources"]["weather"]["status"] = "PARTIAL"
    report.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Partial acquisition report"):
        approved_sources(selected)


def test_rejects_selection_absent_from_lock(selected):
    path = selected / "dvc.lock"
    lock = yaml.safe_load(path.read_text())
    lock["stages"]["preprocess"]["deps"] = [
        item for item in lock["stages"]["preprocess"]["deps"]
        if not item["path"].startswith("data/raw/water_breaks/")
    ]
    path.write_text(yaml.safe_dump(lock))
    with pytest.raises(ValueError, match="differs from dvc.lock"):
        locked_water_break_snapshot(selected)


def test_checks_real_file_bytes_only_when_requested(selected):
    sources = approved_sources(selected)
    lock_path = selected / "dvc.lock"
    lock = yaml.safe_load(lock_path.read_text())
    for name, source in sources.items():
        payload = name.encode()
        source.path.parent.mkdir(parents=True, exist_ok=True)
        source.path.write_bytes(payload)
        relative = source.path.relative_to(selected).as_posix()
        if source.sha256 is None:
            item = next(item for item in lock["stages"]["preprocess"]["deps"] if item["path"] == relative)
            item["md5"] = hashlib.md5(payload).hexdigest()
            item["size"] = len(payload)
        else:
            report = json.loads(source.manifest.read_text())
            entry = next(e for e in report["sources"].values() if e.get("filename") == relative)
            entry["sha256"] = hashlib.sha256(payload).hexdigest()
            entry["bytes"] = len(payload)
            source.manifest.write_text(json.dumps(report))
    lock_path.write_text(yaml.safe_dump(lock))
    assert len(approved_sources(selected, verify_files=True)) == 6
    path = sources["water_breaks"].path
    path.write_bytes(b"x" * len(path.read_bytes()))
    with pytest.raises(ValueError, match="Snapshot hash mismatch"):
        approved_sources(selected, verify_files=True)


def test_new_weather_requires_its_own_combined_hash(selected):
    report = selected / "reports/download_manifest_20261024T153107Z.json"
    obj = json.loads(report.read_text())
    obj["status"] = "OK"
    report.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Missing verified snapshot hash"):
        approved_sources(selected)


def test_approved_sources_are_not_selected_by_newer_candidate_report(selected):
    candidate = selected / "reports/download_manifest_20261130T000000Z.json"
    candidate.write_text('{"snapshot":"20261130T000000Z","sources":{},"errors":{}}')
    assert locked_water_break_snapshot(selected).snapshot_utc == "20261024T153107Z"
