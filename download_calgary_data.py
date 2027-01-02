#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HydroSight: download real Calgary datasets to data/raw. Python standard library only.
Put this file in repository root and press Run in PyCharm.
Existing raw files are preserved; new successful downloads receive UTC snapshot names.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"
STATION_ID = 50430  # Current weather station; preserved for original downloads
HISTORICAL_STATION_ID = 2205  # Calgary Intl Airport historical station
FIRST_YEAR = 2010
HISTORY_FIRST_YEAR = 1960
HISTORY_LAST_YEAR = 2009
SOCRATA = "https://data.calgary.ca/resource"
ARCGIS = "https://services1.arcgis.com/AVP60cs0Q9PEA8rH/ArcGIS/rest/services"
ECCC = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
PAGE_SIZE = 1000
SOCRATA_SOURCES = {
    "water_breaks": ("dpcu-jr23", "water_main_breaks"),
    "pipes": ("w6h9-w33i", "public_water_mains"),
}
ARCGIS_SOURCES = {"hospitals": "Hospital", "schools": "School"}
CITY_LICENCE = "https://data.calgary.ca/stories/s/u45n-7awa/"
ECCC_LICENCE = "https://climate.weather.gc.ca/prods_servs/attachment1_f.html"


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def fetch(url, query=None, tries=3):
    if query:
        url += ("&" if "?" in url else "?") + urllib.parse.urlencode(query)
    error = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "HydroSight-Academic/1.0", "Accept": "*/*"})
            with urllib.request.urlopen(request, timeout=70) as response:
                payload = response.read()
            if not payload:
                raise ValueError("Empty response")
            return payload
        except Exception as exc:
            error = exc
            if attempt + 1 < tries:
                log(f"  Retry {attempt + 1}/{tries}: {exc}")
                time.sleep(attempt + 2)
    raise RuntimeError(f"Request failed: {url}: {error}")


def fetch_json(url, query):
    data = json.loads(fetch(url, query).decode("utf-8-sig"))
    if isinstance(data, dict) and "error" in data:
        raise ValueError(f"Remote API error: {data['error']}")
    return data


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_entry(path, count, source, **extra):
    return {"status": "OK", "filename": str(path.relative_to(ROOT)), "records": count,
            "sha256": sha256(path), "bytes": path.stat().st_size, "source": source,
            "licence": ECCC_LICENCE if source == ECCC else CITY_LICENCE,
            "publisher": "Environment and Climate Change Canada" if source == ECCC else "City of Calgary",
            **extra}


def socrata_metadata(dataset_id):
    """Provider revision hints, not proof that new observations exist."""
    info = fetch_json(f"https://data.calgary.ca/api/views/{dataset_id}.json", {})
    return {
        "rows_updated_at": info.get("rowsUpdatedAt"),
        "view_last_modified": info.get("viewLastModified"),
        "schema": sorted((col["fieldName"], col["dataTypeName"]) for col in info["columns"]),
    }


def download_socrata(dataset_id, subfolder, basename, snapshot, *, capture=False):
    directory = RAW / subfolder
    directory.mkdir(parents=True, exist_ok=True)
    endpoint = f"{SOCRATA}/{dataset_id}.json"
    metadata = socrata_metadata(dataset_id) if capture else None
    count_result = fetch_json(endpoint, {"$select": "count(*)"})
    total = int(count_result[0]["count"])
    if total <= 0:
        raise ValueError("No records returned by Socrata")
    path = directory / f"{basename}_{snapshot}.jsonl"
    if path.exists():
        raise FileExistsError(f"Snapshot already exists: {path}")
    temp = path.with_name(path.name + ".part")
    got = 0
    ids = set()
    log(f"{basename}: expecting {total:,} records")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            for offset in range(0, total, PAGE_SIZE):
                query = {"$limit": PAGE_SIZE, "$offset": offset, "$order": ":id ASC"}
                if capture:
                    query["$select"] = "*, :id"
                batch = fetch_json(endpoint, query)
                if not isinstance(batch, list) or len(batch) != min(PAGE_SIZE, total-offset):
                    raise ValueError(f"Incomplete page at {offset}: got {len(batch) if isinstance(batch,list) else type(batch)}")
                for item in batch:
                    if capture:
                        row_id = item.get(":id")
                        if not row_id or row_id in ids:
                            raise ValueError("Duplicate or missing Socrata row ID")
                        ids.add(row_id)
                    stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
                got += len(batch)
                if got % 5000 == 0 or got == total:
                    log(f"  {got:,}/{total:,}")
        if got != total:
            raise ValueError(f"Count changed during extraction: got {got}, expected {total}")
        if capture:
            final_count = int(fetch_json(endpoint, {"$select": "count(*)"})[0]["count"])
            if final_count != total or socrata_metadata(dataset_id) != metadata:
                raise ValueError("Socrata source changed during capture")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return make_entry(path, got, endpoint, snapshot_utc=snapshot,
                      **({"provider_metadata": metadata} if capture else {}),
                      note="Snapshot of current published records, not proof of historic availability")


def arcgis_revision(layer_info):
    return {"last_edit_date": (layer_info.get("editingInfo") or {}).get("lastEditDate"),
            "object_id_field": layer_info.get("objectIdField") or "OBJECTID",
            "schema": sorted((field["name"], field["type"]) for field in layer_info.get("fields", []))}


def download_arcgis(service, subfolder, basename, snapshot, *, capture=False):
    layer = f"{ARCGIS}/{service}/FeatureServer/0"
    info = fetch_json(layer, {"f": "json"})
    oid = info.get("objectIdField") or "OBJECTID"
    metadata = arcgis_revision(info) if capture else None
    count = fetch_json(layer + "/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"]
    if not isinstance(count, int) or count <= 0:
        raise ValueError("ArcGIS count missing or empty")
    limit = min(int(info.get("maxRecordCount") or 1000), 1000)
    features = []
    log(f"{basename}: expecting {count} records")
    for offset in range(0, count, limit):
        data = fetch_json(layer + "/query", {"where": "1=1", "outFields": "*",
                      "returnGeometry": "true", "outSR": 4326, "f": "geojson",
                      "orderByFields": f"{oid} ASC", "resultOffset": offset,
                      "resultRecordCount": min(limit, count-offset)})
        batch = data.get("features")
        if not isinstance(batch, list) or len(batch) != min(limit, count-offset):
            raise ValueError(f"ArcGIS page incomplete at {offset}")
        features.extend(batch)
        log(f"  {len(features)}/{count}")
    ids = [str(item.get("properties", {}).get(oid)) for item in features]
    if len(set(ids)) != count or "None" in ids:
        raise ValueError("Duplicate/missing ArcGIS OBJECTIDs")
    invalid = sum(not isinstance(x.get("geometry"),dict) or x["geometry"].get("type") != "Point" or
                  not isinstance(x["geometry"].get("coordinates"),list) or len(x["geometry"]["coordinates"]) < 2
                  for x in features)
    if capture:
        final_count = fetch_json(layer + "/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"]
        if final_count != count or arcgis_revision(fetch_json(layer, {"f": "json"})) != metadata:
            raise ValueError("ArcGIS source changed during capture")
    path = RAW / subfolder / f"{basename}_{snapshot}.geojson"
    if path.exists():
        raise FileExistsError(f"Snapshot already exists: {path}")
    save_json(path, {"type": "FeatureCollection", "features": features})
    entry = make_entry(path, count, layer, snapshot_utc=snapshot, invalid_geometries=invalid,
                       **({"provider_metadata": metadata} if capture else {}),
                       note="Current facility locations only, excluded from historical ML features")
    if capture and invalid:
        entry["status"] = "PARTIAL"
        entry["quarantine_reason"] = "Invalid facility geometries in isolated capture"
    return entry


def climate_date(row):
    for key, val in row.items():
        normalized = (key or "").lower().replace(" ", "").replace("/", "").replace("_", "")
        if normalized in ("datetime", "dateheure", "date", "datetimeutc") and val:
            s = str(val).strip()[:10]
            try:
                datetime.strptime(s, "%Y-%m-%d")
                return s
            except ValueError:
                pass
    return None


def number(value):
    if value is None or str(value).strip() in ("", "M", "NA", "Trace", "T"):
        return None
    try:
        return float(str(value).strip().replace(",", "."))
    except ValueError:
        return None


WEATHER_ALIASES = {
    "temp_mean_c": ["Mean Temp (°C)", "Mean Temp (C)", "Température moy. (°C)"],
    "temp_min_c": ["Min Temp (°C)", "Min Temp (C)", "Température min. (°C)"],
    "temp_max_c": ["Max Temp (°C)", "Max Temp (C)", "Température max. (°C)"],
    "precip_mm": ["Total Precip (mm)", "Total Precipitation (mm)"],
    "snow_cm": ["Total Snow (cm)"],
}


def normalize_header(s):
    return s.lower().replace(" ", "").replace("_", "").replace("(", "").replace(")", "").replace("°", "")


def field(row, names):
    normalized = {normalize_header(k): v for k, v in row.items() if k}
    for name in names:
        if normalize_header(name) in normalized:
            return number(normalized[normalize_header(name)])
    return None


def validate_weather_calendar(rows, year, acquired_on, *, allow_unmeasured=False):
    """Reject duplicate/missing calendar records without inventing measurements."""
    dates = [date.fromisoformat(row["date"]) for row in rows]
    if len(dates) != len(set(dates)):
        raise ValueError("Duplicate weather dates")
    measured = [
        day for day, row in zip(dates, rows)
        if any(row[key] is not None for key in (
            "temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm"
        ))
    ]
    if not measured and not allow_unmeasured:
        raise ValueError("No measured weather observations")
    if measured and max(measured) > acquired_on:
        raise ValueError("Weather measurements occur after acquisition")
    first = date(year, 1, 1)
    # Future blank calendar rows are allowed in the acquisition year.
    last = (date(year, 12, 31) if year < acquired_on.year
            else max(measured) if measured else acquired_on)
    expected = {first + timedelta(days=i) for i in range((last - first).days + 1)}
    if not expected.issubset(dates):
        raise ValueError("Missing weather calendar dates")
    return max(measured).isoformat() if measured else None


def download_weather(snapshot, first_year=FIRST_YEAR, last_year=None, station_id=STATION_ID, *, capture=False):
    acquired_on = datetime.strptime(snapshot, "%Y%m%dT%H%M%SZ").date()
    if last_year is None:
        last_year = acquired_on.year
    if not first_year <= last_year <= acquired_on.year:
        raise ValueError("Invalid acquisition year range")
    directory = RAW / "weather"
    directory.mkdir(parents=True, exist_ok=True)
    yearly, failures, coverage, data = [], {}, {}, []
    for year in range(first_year, last_year + 1):
        path = directory / f"daily_weather_eccc_{station_id}_{year}_{snapshot}.csv"
        try:
            log(f"weather: {year}")
            payload = fetch(ECCC, {"format": "csv", "stationID": station_id,
                                   "Year": year, "Month": 1, "Day": 1,
                                   "timeframe": 2, "submit": "Download Data"})
            if payload.lstrip()[:20].lower().startswith((b"<html", b"<!doctype html")):
                raise ValueError("ECCC sent HTML instead of CSV")
            text = payload.decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(io.StringIO(text))
            headers = reader.fieldnames or []
            if not headers or not any("date" in (x or "").lower() for x in headers):
                raise ValueError(f"Unexpected climate headers: {headers[:8]}")
            if capture and any(not set(map(normalize_header, names)).intersection(map(normalize_header, headers))
                               for names in WEATHER_ALIASES.values()):
                raise ValueError("Unexpected ECCC measurement columns")
            rows = list(reader)
            selected = []
            for row in rows:
                dt = climate_date(row)
                if dt and dt.startswith(str(year)):
                    selected.append({"date": dt, "station_id": station_id,
                                     **{name: field(row, aliases) for name, aliases in WEATHER_ALIASES.items()}})
            if not selected:
                raise ValueError("No observations for expected year")
            # The pinned 2026 manifest has complete but unmeasured 2010/2011
            # calendars at station 50430. A new calendar year can also have
            # no published measurements yet. Preserve real blank rows, never
            # reinterpret a previously measured year as empty.
            unmeasured = not any(r[k] is not None for r in selected for k in WEATHER_ALIASES)
            allow_unmeasured = (capture and unmeasured and
                                (year == acquired_on.year or (station_id == STATION_ID and year in {2010, 2011})))
            if not allow_unmeasured and not any(any(r[k] is not None for k in ("temp_mean_c", "temp_min_c", "temp_max_c")) for r in selected):
                raise ValueError("No measured temperature values for expected year")
            last_measured_date = validate_weather_calendar(selected, year, acquired_on, allow_unmeasured=allow_unmeasured)
            if path.exists():
                raise FileExistsError(f"Snapshot already exists: {path}")
            temp = path.with_name(path.name + ".part")
            try:
                temp.write_bytes(payload)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
            yearly.append(make_entry(path, len(selected), ECCC, station_id=station_id, year=year))
            coverage[str(year)] = {"days": len(set(r["date"] for r in selected)),
                                   "last_measured_date": last_measured_date,
                                   "min_temp_days": sum(r["temp_min_c"] is not None for r in selected),
                                   "max_temp_days": sum(r["temp_max_c"] is not None for r in selected),
                                   "precip_days": sum(r["precip_mm"] is not None for r in selected),
                                   "snow_days": sum(r["snow_cm"] is not None for r in selected)}
            if capture:
                coverage[str(year)]["measurement_status"] = "NO_MEASUREMENTS" if allow_unmeasured else "MEASURED"
            data.extend(selected)
            log(f"  {len(selected)} daily rows, min temp: {coverage[str(year)]['min_temp_days']}")
        except Exception as exc:
            failures[str(year)] = str(exc)
            log(f"  FAILED {year}: {exc}")
    combined = None
    if data:
        combined = directory / f"daily_weather_calgary_{first_year}_{last_year}_{snapshot}.csv"
        if combined.exists():
            raise FileExistsError(f"Snapshot already exists: {combined}")
        temp = combined.with_name(combined.name + ".part")
        try:
            with temp.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["date", "station_id", "temp_mean_c", "temp_min_c",
                                                              "temp_max_c", "precip_mm", "snow_cm"])
                writer.writeheader()
                writer.writerows(sorted(data, key=lambda x: x["date"]))
            os.replace(temp, combined)
        finally:
            temp.unlink(missing_ok=True)
    return {"status": "OK" if not failures else "PARTIAL", "source": ECCC,
            "station_id": station_id, "records": len(data), "annual_files": yearly,
            "combined_file": str(combined.relative_to(ROOT)) if combined else None,
            "combined_sha256": sha256(combined) if combined else None,
            "combined_bytes": combined.stat().st_size if combined else None,
            "snapshot_utc": snapshot,
            "licence": ECCC_LICENCE, "publisher": "Environment and Climate Change Canada",
            "annual_coverage": coverage, "failed_years": failures,
            "note": "Observed climate from the forecast horizon must NEVER be used as predictor"}


def require_clean_dvc_raw():
    """Protect the current DVC snapshot before adding new source files."""
    if not RAW.is_dir() or not (ROOT / "data" / "raw.dvc").is_file():
        raise RuntimeError(
            "Materialize the existing raw dataset first: dvc pull data/raw.dvc"
        )
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "status", "--json", "data/raw.dvc"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    if json.loads(result.stdout):
        raise RuntimeError(
            "Raw data differ from the recorded DVC snapshot. "
            "Review and version or restore the existing changes before acquisition."
        )


def version_raw_data():
    """Record successfully acquired data locally without publishing or committing."""
    subprocess.run(
        [sys.executable, "-m", "dvc", "add", "data/raw"],
        cwd=ROOT,
        check=True,
    )
    log("Raw dataset versioned locally. Review data/raw.dvc and manifests before dvc push.")


def probe_sources(manifest_path):
    """Check provider revision hints; an equal hint never proves equal content."""
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (report.get("status", "OK") != "OK" or report.get("errors")
            or not manifest_path.stem.endswith("_" + report["snapshot"])
            or not report.get("sources")
            or set(report.get("requested_sources", report["sources"])) != set(report["sources"])
            or any(entry.get("status") != "OK" for entry in report["sources"].values())):
        raise ValueError("Probe requires a successful dated manifest")
    results = {}
    for name, entry in report["sources"].items():
        previous = entry.get("provider_metadata") or {}
        try:
            if name in SOCRATA_SOURCES:
                current = socrata_metadata(SOCRATA_SOURCES[name][0])
                token = "rows_updated_at"
            elif name in ARCGIS_SOURCES:
                layer = f"{ARCGIS}/{ARCGIS_SOURCES[name]}/FeatureServer/0"
                current = arcgis_revision(fetch_json(layer, {"f": "json"}))
                token = "last_edit_date"
            elif name in {"weather", "weather_history"}:
                results[name] = {"status": "CAPTURE_REQUIRED", "reason": "No verified source-wide revision token"}
                continue
            else:
                raise ValueError(f"Unknown source: {name}")
            # Round-trip provider tuples to the JSON representation in the manifest.
            current = json.loads(json.dumps(current))
            match = bool(previous.get(token) and current.get(token) and current == previous)
            results[name] = {"status": "UNCHANGED_HINT" if match else "CAPTURE_REQUIRED",
                             "provider_metadata": current}
        except Exception as exc:
            results[name] = {"status": "PROBE_FAILED", "error": str(exc)}
    return {"checked_at": datetime.now(timezone.utc).isoformat(),
            "baseline": report["snapshot"], "sources": results}


def main():
    parser = argparse.ArgumentParser(description="Acquire real Calgary source snapshots.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Refresh the five sources (default).")
    mode.add_argument("--history-only", action="store_true", help="Acquire ECCC 1960–2009 only.")
    parser.add_argument("--version-dvc", action="store_true", help="Version successful acquisitions locally.")
    mode.add_argument("--probe-manifest", type=Path, help="Check revision hints against a dated capture.")
    parser.add_argument("--probe-output", type=Path, help="New report path for --probe-manifest.")
    parser.add_argument("--capture-dir", type=Path,
                        help="Create a new, isolated capture directory (no DVC or latest pointer writes).")
    parser.add_argument("--source", action="append", choices=["water_breaks", "pipes", "hospitals", "schools", "weather"],
                        help="Restrict isolated capture to selected sources; repeat for multiple sources.")
    args = parser.parse_args()
    global ROOT, RAW, REPORTS
    if args.probe_manifest:
        if not args.probe_output or args.capture_dir or args.version_dvc or args.source:
            parser.error("Probe requires --probe-output and cannot capture or version data.")
        if args.probe_output.resolve().is_relative_to(ROOT.resolve()):
            parser.error("Probe report must be outside the repository.")
        result = probe_sources(args.probe_manifest)
        with args.probe_output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
        if any(value["status"] == "PROBE_FAILED" for value in result["sources"].values()):
            raise SystemExit(1)
        return
    if args.probe_output:
        parser.error("--probe-output requires --probe-manifest")
    capture = args.capture_dir is not None
    if args.source and not capture:
        parser.error("--source requires --capture-dir")
    if capture:
        if args.version_dvc or (args.source and args.history_only):
            parser.error("Isolated capture cannot version DVC or mix historical and selected sources.")
        destination = args.capture_dir.resolve()
        if destination.is_relative_to(ROOT.resolve()):
            parser.error("Capture directory must be outside the repository.")
        destination.mkdir(parents=True, exist_ok=False)
        ROOT = destination
        RAW = ROOT / "data" / "raw"
        REPORTS = ROOT / "reports"
    else:
        require_clean_dvc_raw()
    version_dvc = args.version_dvc

    historical_only = args.history_only
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for folder in ("water_breaks", "pipes", "weather", "hospitals", "schools"):
        (RAW / folder).mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest = {"run_utc": datetime.now(timezone.utc).isoformat(), "snapshot": stamp,
                "project": "HydroSight", "sources": {}, "errors": {},
                "caution": "Data collection does not certify absence of temporal leakage or future update cadence."}
    capture_options = {"capture": True} if capture else {}
    tasks = [
        (name, lambda name=name, dataset=dataset, basename=basename:
         download_socrata(dataset, name, basename, stamp, **capture_options))
        for name, (dataset, basename) in SOCRATA_SOURCES.items()
    ] + [
        (name, lambda name=name, service=service:
         download_arcgis(service, name, name, stamp, **capture_options))
        for name, service in ARCGIS_SOURCES.items()
    ] + [("weather", lambda: download_weather(stamp, **capture_options))]
    if historical_only:
        tasks = [("weather_history", lambda: download_weather(
            stamp, HISTORY_FIRST_YEAR, HISTORY_LAST_YEAR, HISTORICAL_STATION_ID, **capture_options))]
    if args.source:
        tasks = [(name, action) for name, action in tasks if name in args.source]
    manifest["requested_sources"] = [name for name, _ in tasks]
    log("HydroSight — historical weather download" if historical_only else "HydroSight — real dataset download")
    log(f"Target: {RAW}")
    if historical_only:
        log("Downloading ONLY ECCC climate history, 1960–2009; other datasets untouched")
    for name, action in tasks:
        try:
            manifest["sources"][name] = action()
            log(f"COMPLETED: {name}")
        except Exception as exc:
            manifest["errors"][name] = f"{type(exc).__name__}: {exc}"
            log(f"FAILED: {name}: {exc}")
    report_path = REPORTS / f"download_{'weather_history_' if historical_only else 'manifest_'}{stamp}.json"
    successful = (
        not manifest["errors"]
        and len(manifest["sources"]) == len(tasks)
        and all(entry.get("status") == "OK" for entry in manifest["sources"].values())
    )
    manifest["status"] = "OK" if successful else "PARTIAL"
    if report_path.exists():
        raise FileExistsError(f"Manifest already exists: {report_path}")
    save_json(report_path, manifest)
    if successful and not historical_only and not capture:
        latest = REPORTS / "latest_download_manifest.json"
        save_json(latest, manifest)
    log(f"Manifest: {report_path}")
    log(f"Sources completed: {len(manifest['sources'])}/{len(tasks)}; failed: {len(manifest['errors'])}")
    if not successful:
        log("Some sources failed or historical weather coverage is partial. Read the manifest; valid downloads are preserved.")
        sys.exit(1)
    if version_dvc:
        version_raw_data()
    else:
        log("New raw data are not yet versioned. Review the acquisition manifest before dvc add data/raw.")
    if capture:
        log("Isolated source capture complete. Compare dated manifests before downstream processing.")
    else:
        log("Historical weather finished." if historical_only else "All five sources downloaded. Next step: EDA (no model training performed).")


if __name__ == "__main__":
    main()
