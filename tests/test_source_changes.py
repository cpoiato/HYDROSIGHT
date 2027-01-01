"""Isolated acquisition and change detection tests; fixtures are not real evidence."""
import hashlib
import json
from pathlib import Path

import pytest

import download_calgary_data as acquisition
from hydrosight.source_changes import compare_captures, compare_source, read_capture


def capture(tmp_path, stamp, rows, *, metadata=None, status="OK"):
    root = tmp_path / stamp
    raw = root / "data" / "raw"
    reports = root / "reports"
    raw.mkdir(parents=True)
    reports.mkdir()
    data = raw / f"water_main_breaks_{stamp}.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    data.write_bytes(payload)
    report = reports / f"download_manifest_{stamp}.json"
    report.write_text(json.dumps({
        "status": status, "snapshot": stamp, "requested_sources": ["water_breaks"],
        "sources": {"water_breaks": {
            "status": "OK", "source": "https://data.calgary.ca/resource/dpcu-jr23.json",
            "filename": data.relative_to(root).as_posix(),
            "records": len(rows), "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload), "provider_metadata": metadata or {},
        }}, "errors": {},
    }))
    return report, data


def row(key, day, status="ACTIVE"):
    return {":id": key, "break_date": day, "status": status}


def test_unchanged_content_and_metadata_are_distinguished(tmp_path):
    rows = [row("a", "1999-01-01"), row("b", "2024-01-01")]
    before, path = capture(tmp_path, "20270101T000000Z", rows, metadata={"rows_updated_at": 1})
    after, _ = capture(tmp_path, "20270101T010000Z", list(reversed(rows)), metadata={"rows_updated_at": 2})
    original = path.read_bytes()
    result = compare_captures(before, after)
    assert result["status"] == "UNCHANGED"
    assert result["downstream_required"] is False
    assert result["sources"]["water_breaks"]["provider_metadata_changed"]
    assert path.read_bytes() == original
    assert result == compare_captures(before, after)


def test_late_correction_and_new_record(tmp_path):
    before, _ = capture(tmp_path, "20270101T000000Z", [row("a", "2020-01-01")])
    after, _ = capture(tmp_path, "20270101T010000Z", [
        row("a", "2020-02-01"), row("b", "2026-12-01")])
    result = compare_captures(before, after)
    delta = result["sources"]["water_breaks"]
    assert result["downstream_required"]
    assert (delta["added"], delta["removed"], delta["corrected"]) == (1, 0, 1)
    assert delta["affected_dates"] == ["2020-01-01", "2020-02-01", "2026-12-01"]


def test_deletion(tmp_path):
    rows = [row("a", "2020-01-01"), row("b", "2021-01-01")]
    before, _ = capture(tmp_path, "20270101T000000Z", rows)
    after, _ = capture(tmp_path, "20270101T010000Z", rows[1:])
    result = compare_captures(before, after)
    assert result["sources"]["water_breaks"]["removed"] == 1
    assert result["sources"]["water_breaks"]["affected_dates"] == ["2020-01-01"]


def test_schema_change_requires_review(tmp_path):
    rows = [row("a", "2020-01-01")]
    before, _ = capture(tmp_path, "20270101T000000Z", rows, metadata={"schema": [["break_date", "date"]]})
    after, _ = capture(tmp_path, "20270101T010000Z", rows, metadata={"schema": [["break_date", "text"]]})
    result = compare_captures(before, after)
    assert result["status"] == "REVIEW_REQUIRED" and not result["downstream_required"]


def test_legacy_no_id_does_not_invent_correction(tmp_path):
    before, _ = capture(tmp_path, "20270101T000000Z", [{"break_date": "2020-01-01", "status": "ACTIVE"}])
    after, _ = capture(tmp_path, "20270101T010000Z", [row("a", "2020-02-01")])
    result = compare_captures(before, after)
    delta = result["sources"]["water_breaks"]
    assert result["status"] == "REVIEW_REQUIRED"
    assert delta["identity"] == "content_multiset" and delta["corrected"] is None
    assert (delta["unmatched_before"], delta["unmatched_after"]) == (1, 1)


def test_provider_regenerated_ids_are_not_new_events(tmp_path):
    before, _ = capture(tmp_path, "20270101T000000Z", [row("a", "2020-01-01")])
    after, _ = capture(tmp_path, "20270101T010000Z", [row("b", "2020-01-01")])
    result = compare_captures(before, after)
    assert result["status"] == "UNCHANGED"
    assert result["sources"]["water_breaks"]["identity"] == "provider_key_reassigned"


def test_duplicates_and_corrupt_or_partial_capture_fail_closed(tmp_path):
    before, _ = capture(tmp_path, "20270101T000000Z", [row("a", "2020-01-01")])
    after, path = capture(tmp_path, "20270101T010000Z", [row("a", "2020-01-01")] * 2)
    with pytest.raises(ValueError, match="Duplicate stable key"):
        compare_captures(before, after)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Unverified capture bytes"):
        compare_captures(before, after)
    partial, _ = capture(tmp_path, "20270101T020000Z", [row("a", "2020-01-01")], status="PARTIAL")
    with pytest.raises(ValueError, match="Incomplete"):
        read_capture(partial)


def test_weather_blank_calendar_rows_are_not_observations():
    def weather(day, temp):
        return {"date": day, "station_id": "50430", "temp_mean_c": temp,
                "temp_min_c": "", "temp_max_c": "", "precip_mm": "", "snow_cm": ""}
    entry = {"source": "ECCC", "station_id": 50430}
    before = (entry, [weather("2026-12-31", "1")])
    after = (entry, [weather("2026-12-31", "1.0"), weather("2027-01-01", "")])
    assert compare_source("weather", before, after)["status"] == "UNCHANGED"
    delta = compare_source("weather", after, (entry, [
        weather("2026-12-31", "1.0"), weather("2027-01-01", "2")]))
    assert delta["added"] == 1 and delta["affected_dates"] == ["2027-01-01"]


def test_acquisition_refuses_mutation_and_keeps_partial(tmp_path, monkeypatch):
    repository = tmp_path / "repo"
    repository.mkdir()
    destination = tmp_path / "capture"
    monkeypatch.setattr(acquisition, "ROOT", repository)
    monkeypatch.setattr(acquisition, "RAW", repository / "data" / "raw")
    monkeypatch.setattr(acquisition, "REPORTS", repository / "reports")
    def forbidden():
        pytest.fail("DVC is not allowed for isolated acquisition")
    monkeypatch.setattr(acquisition, "require_clean_dvc_raw", forbidden)
    monkeypatch.setattr(acquisition, "version_raw_data", forbidden)
    monkeypatch.setattr(acquisition, "download_socrata", lambda *a, **k: {"status": "PARTIAL"})
    monkeypatch.setattr("sys.argv", ["download_calgary_data.py", "--capture-dir", str(destination),
                                    "--source", "water_breaks"])
    with pytest.raises(SystemExit) as exc:
        acquisition.main()
    assert exc.value.code == 1
    assert not (destination / "reports/latest_download_manifest.json").exists()
    assert not list(repository.iterdir())
    with pytest.raises(FileExistsError):
        # Existing directories are never used as new captures.
        monkeypatch.setattr(acquisition, "ROOT", repository)
        acquisition.main()


def test_probe_is_only_hint_and_missing_token_requires_capture(tmp_path, monkeypatch):
    before, _ = capture(tmp_path, "20270101T000000Z", [row("a", "2020-01-01")],
                        metadata={"rows_updated_at": 123, "schema": [["break_date", "date"]]})
    monkeypatch.setattr(acquisition, "socrata_metadata",
                        lambda _: {"rows_updated_at": 123, "schema": [("break_date", "date")]})
    assert acquisition.probe_sources(before)["sources"]["water_breaks"]["status"] == "UNCHANGED_HINT"
    monkeypatch.setattr(acquisition, "socrata_metadata",
                        lambda _: {"rows_updated_at": None, "schema": []})
    assert acquisition.probe_sources(before)["sources"]["water_breaks"]["status"] == "CAPTURE_REQUIRED"


def test_socrata_capture_checks_revision_and_duplicate_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "RAW", tmp_path / "data/raw")
    meta = iter([{"rows_updated_at": 1}, {"rows_updated_at": 2}])
    monkeypatch.setattr(acquisition, "socrata_metadata", lambda _: next(meta))
    def response(url, query):
        if query["$select"] == "count(*)":
            return [{"count": "1"}]
        assert query["$select"] == "*, :id"
        return [row("a", "2020-01-01")]
    monkeypatch.setattr(acquisition, "fetch_json", response)
    with pytest.raises(ValueError, match="changed during capture"):
        acquisition.download_socrata("source", "water_breaks", "breaks", "20270101T000000Z", capture=True)
    assert not list((tmp_path / "data/raw/water_breaks").iterdir())


def test_check_update_defers_hint_not_verified_no_change(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from scripts import check_source_update as runner
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    before, _ = capture(tmp_path, stamp, [row("a", "2020-01-01")])
    monkeypatch.setattr(runner.acquisition, "probe_sources",
                        lambda _: {"sources": {"water_breaks": {"status": "UNCHANGED_HINT"}}})
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("Unnecessary download"))
    output = tmp_path / "review"
    result = runner.check_update(before, output)
    assert result["status"] == "DEFERRED_HINT" and not result["downstream_required"]
    assert (output / "probe.json").is_file()
    with pytest.raises(FileExistsError):
        runner.check_update(before, output)


def test_check_update_requires_full_capture_when_due(tmp_path, monkeypatch):
    from scripts import check_source_update as runner
    before, _ = capture(tmp_path, "20200101T000000Z", [row("a", "2019-01-01")])
    after, _ = capture(tmp_path, "20200102T000000Z", [row("a", "2019-01-01")])
    monkeypatch.setattr(runner.acquisition, "probe_sources",
                        lambda _: {"sources": {"water_breaks": {"status": "UNCHANGED_HINT"}}})
    def run(command, **kwargs):
        import shutil
        assert command[-2:] == ["--source", "water_breaks"]
        shutil.copytree(after.parent.parent, Path(command[3]))
    monkeypatch.setattr(runner.subprocess, "run", run)
    result = runner.check_update(before, tmp_path / "review")
    assert result["status"] == "UNCHANGED" and not result["downstream_required"]


def test_probe_failure_preserves_baseline(tmp_path, monkeypatch):
    from scripts import check_source_update as runner
    before, data = capture(tmp_path, "20200101T000000Z", [row("a", "2019-01-01")])
    original = data.read_bytes()
    monkeypatch.setattr(runner.acquisition, "probe_sources",
                        lambda _: {"sources": {"water_breaks": {"status": "PROBE_FAILED"}}})
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: pytest.fail("Must fail closed"))
    output = tmp_path / "review"
    with pytest.raises(RuntimeError, match="probe failed"):
        runner.check_update(before, output)
    assert original == data.read_bytes()
    assert not (output / "comparison.json").exists()


def test_pipe_and_facility_identity():
    entry = {"source": "Calgary"}
    before = (entry, [{"globalid": "A", "diam": "10"}, {"globalid": "B", "diam": "15"}])
    after = (entry, [{"globalid": "a", "diam": "12"}, {"globalid": "B", "diam": "15"}])
    delta = compare_source("pipes", before, after)
    assert (delta["added"], delta["removed"], delta["corrected"]) == (0, 0, 1)
    def facility(object_id, name):
        return {"properties": {"OBJECTID": object_id, "NAME": name},
                "geometry": {"type": "Point", "coordinates": [0, 1]}}
    delta = compare_source("schools", (entry, [facility(1, "A")]),
                           (entry, [facility(1, "B")]))
    assert delta["corrected"] == 1


def test_simultaneous_water_break_add_remove_requires_identity_review(tmp_path):
    before, _ = capture(tmp_path, "20270101T000000Z", [row("a", "2020-01-01")])
    after, _ = capture(tmp_path, "20270101T010000Z", [row("b", "2020-02-01")])
    result = compare_captures(before, after)
    assert result["status"] == "REVIEW_REQUIRED" and not result["downstream_required"]


def test_valid_unmeasured_weather_calendar_is_not_a_new_observation(tmp_path, monkeypatch):
    from datetime import date, timedelta
    monkeypatch.setattr(acquisition, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "RAW", tmp_path / "data/raw")

    def response(url, query):
        year = query["Year"]
        days = (date(year + 1, 1, 1) - date(year, 1, 1)).days
        header = "Date/Time,Mean Temp (°C),Min Temp (°C),Max Temp (°C),Total Precip (mm),Total Snow (cm)\n"
        return (header + "".join(f"{date(year, 1, 1) + timedelta(days=i)},,,,,\n"
                                 for i in range(days))).encode()
    monkeypatch.setattr(acquisition, "fetch", response)
    historical = acquisition.download_weather("20270101T010000Z", 2010, 2010, capture=True)
    assert historical["status"] == "OK"
    assert historical["annual_coverage"]["2010"]["measurement_status"] == "NO_MEASUREMENTS"
    assert historical["annual_coverage"]["2010"]["last_measured_date"] is None
    current = acquisition.download_weather("20270101T020000Z", 2027, 2027, capture=True)
    assert current["status"] == "OK"
    assert current["annual_coverage"]["2027"]["last_measured_date"] is None
    unexpected = acquisition.download_weather("20270101T030000Z", 2025, 2025, capture=True)
    assert unexpected["status"] == "PARTIAL"
    legacy = acquisition.download_weather("20270101T040000Z", 2010, 2010)
    assert legacy["status"] == "PARTIAL"


def test_unknown_weather_columns_not_mistaken_for_no_data(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "RAW", tmp_path / "data/raw")
    monkeypatch.setattr(acquisition, "fetch", lambda *args: b"Date/Time,Unknown\n2027-01-01,1\n")
    result = acquisition.download_weather("20270101T010000Z", 2027, 2027, capture=True)
    assert result["status"] == "PARTIAL"
    assert "measurement columns" in result["failed_years"]["2027"]


def test_invalid_facility_geometry_is_retained_but_quarantined(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "RAW", tmp_path / "data/raw")
    def fetch(url, query):
        if query.get("returnCountOnly"):
            return {"count": 1}
        if query.get("f") == "geojson":
            return {"features": [{"properties": {"OBJECTID": 1}, "geometry": None}]}
        return {"objectIdField": "OBJECTID", "fields": [], "editingInfo": {"lastEditDate": 1}}
    monkeypatch.setattr(acquisition, "fetch_json", fetch)
    result = acquisition.download_arcgis("School", "schools", "schools", "20270101T000000Z", capture=True)
    assert result["status"] == "PARTIAL" and result["invalid_geometries"] == 1
    assert (tmp_path / result["filename"]).is_file()


@pytest.mark.parametrize("source,intermediate", [
    ("water_breaks", ["break_history", "spatial_relationships"]),
    ("pipes", ["spatial_relationships"]),
    ("weather", []), ("weather_history", []), ("schools", []), ("hospitals", []),
])
def test_data_stage_candidates_follow_preprocessed_dependencies(source, intermediate):
    from scripts.plan_source_refresh import candidate_stages

    assert candidate_stages([source]) == [
        "preprocess", *intermediate, "feature_engineering", "feature_engineering_v4"
    ]


def test_review_gate_separates_pinned_bytes_from_capture_deltas(tmp_path):
    from scripts.plan_source_refresh import plan

    rows = [row("a", "2020-01-01")]
    before, _ = capture(tmp_path, "20270101T000000Z", rows)
    same, _ = capture(tmp_path, "20270102T000000Z", rows)
    report = plan(before, same)
    assert report["candidate_stages"] == []
    assert report["approved_input_comparison"]["water_breaks"]["relation"] == "DIFFERENT_BYTES"
    assert report["execution_authorized"] is False
    changed, path = capture(tmp_path, "20270103T000000Z", [row("a", "2020-02-01")])
    report = plan(before, changed)
    assert report["comparison"]["sources"]["water_breaks"]["affected_dates"] == [
        "2020-01-01", "2020-02-01"]
    assert report["candidate_stages"][0] == "preprocess"
    assert "operational_training" not in report["candidate_stages"]
    assert report["execution_authorized"] is False
    assert report["approved_input_comparison"]["water_breaks"]["candidate_sha256"] == (
        hashlib.sha256(path.read_bytes()).hexdigest())
    ambiguous, _ = capture(tmp_path, "20270104T000000Z", [row("b", "2021-01-01")])
    assert plan(before, ambiguous)["candidate_stages"] == []
    partial, _ = capture(tmp_path, "20270105T000000Z", rows, status="PARTIAL")
    with pytest.raises(ValueError, match="Incomplete"):
        plan(before, partial)


def test_stage_plan_is_independent_of_yaml_order(tmp_path):
    import yaml
    from scripts.plan_source_refresh import candidate_stages

    graph = yaml.safe_load((Path(__file__).resolve().parents[1] / "dvc.yaml").read_text())
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(graph, sort_keys=True))
    assert candidate_stages(["pipes", "weather", "water_breaks"], tmp_path) == [
        "preprocess", "break_history", "spatial_relationships",
        "feature_engineering", "feature_engineering_v4",
    ]


def test_review_report_never_overwrites_evidence(tmp_path, monkeypatch):
    import sys
    from scripts.plan_source_refresh import main

    rows = [row("a", "2020-01-01")]
    first, _ = capture(tmp_path, "20270101T000000Z", rows)
    second, _ = capture(tmp_path, "20270102T000000Z", rows)
    output = tmp_path / "plan.json"
    monkeypatch.setattr(sys, "argv", ["plan", str(first), str(second), "--output", str(output)])
    main()
    original = output.read_bytes()
    assert json.loads(original)["candidate_stages"] == []
    with pytest.raises(FileExistsError):
        main()
    assert output.read_bytes() == original


def test_native_dvc_weather_only_replay(tmp_path):
    """Exercise real DVC invalidation using only disposable test inputs and outputs."""
    import os
    import re
    import subprocess
    import sys
    import yaml
    from scripts.plan_source_refresh import candidate_stages

    pytest.importorskip("dvc")
    env = dict(os.environ, HOME=str(tmp_path), DVC_NO_ANALYTICS="1",
               DVC_SITE_CACHE_DIR=str(tmp_path / "site-cache"))

    def dvc(*args):
        return subprocess.run([sys.executable, "-m", "dvc", *args], env=env, cwd=tmp_path,
                              text=True, capture_output=True, check=True).stdout

    dvc("init", "--no-scm")
    original = yaml.safe_load((Path(__file__).resolve().parents[1] / "dvc.yaml").read_text())
    stages = original["stages"]
    for name, spec in stages.items():
        if name == "operational_training":
            spec["cmd"] = "exit 1"
            continue
        inputs = [dep for dep in spec["deps"] if dep.startswith("data/pipeline/")]
        if name == "preprocess":
            inputs = ["weather.txt"]
        spec["deps"] = inputs
        spec["cmd"] = f"{sys.executable} fixture.py {name}"
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(original))
    (tmp_path / "fixture.py").write_text("""
from pathlib import Path
import sys
import yaml
stages = yaml.safe_load(Path("dvc.yaml").read_text())["stages"]
stage = stages[sys.argv[1]]
out = Path(stage["outs"][0])
out.mkdir(parents=True)
for target in stages.values():
    for dep in target["deps"]:
        if Path(dep).parent == out:
            value = "fixed"
            if sys.argv[1] != "preprocess" or dep.endswith("/weather.jsonl"):
                value = Path("weather.txt").read_text()
            Path(dep).write_text(value)
""")
    weather = tmp_path / "weather.txt"
    weather.write_text("first")
    dvc("repro", "feature_engineering_v4")
    weather.write_text("corrected")
    log = dvc("repro", "feature_engineering_v4")
    assert re.findall(r"Running stage '([^']+)'", log) == candidate_stages(["weather"])
    assert "Running stage" not in dvc("repro", "feature_engineering_v4")
