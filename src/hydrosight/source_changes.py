"""Compare two immutable acquisition manifests without selecting or modifying data.

Provider revision metadata is a hint. Only verified record content and identity
can establish a change. Legacy break snapshots without stable IDs are comparable
by content, but unmatched records cannot be called additions or deletions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import io
from collections import Counter
from datetime import date, datetime
from pathlib import Path

WEATHER_FIELDS = ("temp_mean_c", "temp_min_c", "temp_max_c", "precip_mm", "snow_cm")
SOURCES = {"water_breaks", "pipes", "hospitals", "schools", "weather", "weather_history"}


def canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read_capture(manifest: Path):
    report = json.loads(manifest.read_text(encoding="utf-8"))
    stamp = report["snapshot"]
    datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
    if not manifest.stem.endswith("_" + stamp):
        raise ValueError("Use a dated immutable acquisition manifest")
    sources = report["sources"]
    if (report.get("status", "OK") != "OK" or report.get("errors") or not sources
            or not set(sources) <= SOURCES
            or set(report.get("requested_sources", sources)) != set(sources)):
        raise ValueError("Incomplete or unsuccessful acquisition")
    root = manifest.resolve().parent.parent
    result = {}
    for name, entry in sources.items():
        if entry.get("status") != "OK" or entry.get("snapshot_utc", stamp) != stamp:
            raise ValueError(f"Invalid acquisition entry: {name}")
        relative = Path(entry.get("filename") or entry["combined_file"])
        path = (root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts
                or relative.parts[:2] != ("data", "raw")
                or not path.is_relative_to(root / "data" / "raw")
                or not path.stem.endswith("_" + stamp)):
            raise ValueError(f"Invalid capture path: {name}")
        payload = path.read_bytes()
        digest = entry.get("sha256", entry.get("combined_sha256"))
        size = entry.get("bytes", entry.get("combined_bytes"))
        if digest is None or len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unverified capture bytes: {name}")
        if name.startswith("weather"):
            reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
            if set(reader.fieldnames or ()) != {"date", "station_id", *WEATHER_FIELDS}:
                raise ValueError(f"Invalid weather schema: {name}")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError(f"Invalid weather row: {name}")
        elif name in {"hospitals", "schools"}:
            collection = json.loads(payload)
            if collection.get("type") != "FeatureCollection":
                raise ValueError(f"Invalid GeoJSON: {name}")
            rows = collection["features"]
        else:
            rows = [json.loads(line) for line in payload.splitlines()]
        if not isinstance(rows, list) or not rows or len(rows) != entry["records"]:
            raise ValueError(f"Capture record count differs: {name}")
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid record: {name}")
        result[name] = (entry, rows)
    return stamp, result


def comparable_rows(name, entry, rows):
    """Return (key, canonical content, event date) without fabricating identity."""
    output = []
    seen = set()
    for row in rows:
        if name.startswith("weather"):
            day = date.fromisoformat(row["date"]).isoformat()
            if not row["station_id"] or (entry.get("station_id") is not None
                    and row["station_id"] != str(entry["station_id"])):
                raise ValueError("Unexpected weather station")
            key = (row["station_id"], day)
            # Compare all calendar keys for duplicates, but do not turn blank
            # provider calendar rows into newly observed weather.
            if key in seen:
                raise ValueError("Duplicate weather calendar key")
            seen.add(key)
            if all(row[field] == "" for field in WEATHER_FIELDS):
                continue
            content = dict(row)
            for field in WEATHER_FIELDS:
                content[field] = float(row[field]) if row[field] != "" else None
        elif name in {"hospitals", "schools"}:
            props = row["properties"]
            field = (entry.get("provider_metadata") or {}).get("object_id_field", "OBJECTID")
            key = str(props[field]) if props.get(field) is not None else None
            if key is None or not isinstance(row.get("geometry"), dict):
                raise ValueError("Missing facility identity or geometry")
            content = {"properties": props, "geometry": row["geometry"]}
            day = None
        else:
            content = {k: v for k, v in row.items() if k != ":id"}
            if name == "pipes":
                key = row.get("globalid")
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Missing pipe globalid")
                key = key.strip().lower()
                day = None
            else:
                key = row.get(":id")
                raw_date = row.get("break_date")
                day = date.fromisoformat(str(raw_date)[:10]).isoformat() if raw_date else None
        output.append((key, canonical(content), day))
    return output


def compare_source(name, before, after):
    old_entry, old_rows = before
    new_entry, new_rows = after
    if old_entry.get("source") != new_entry.get("source") or old_entry.get("station_id") != new_entry.get("station_id"):
        raise ValueError("Provider or station changed; compare like-for-like captures")
    old = comparable_rows(name, old_entry, old_rows)
    new = comparable_rows(name, new_entry, new_rows)
    old_meta = old_entry.get("provider_metadata") or {}
    new_meta = new_entry.get("provider_metadata") or {}
    schema_changed = ("schema" in old_meta and "schema" in new_meta
                      and old_meta["schema"] != new_meta["schema"])
    observed_fields_changed = (set().union(*(r.keys() for r in old_rows)) !=
                               set().union(*(r.keys() for r in new_rows)))
    # Adding the explicitly requested Socrata key is acquisition metadata,
    # rather than a change to the underlying published schema.
    if name in {"pipes", "water_breaks"}:
        observed_fields_changed = (
            set().union(*(r.keys() for r in old_rows)) - {":id"} !=
            set().union(*(r.keys() for r in new_rows)) - {":id"})
    old_counts = Counter(value for _, value, _ in old)
    new_counts = Counter(value for _, value, _ in new)
    report = {"records_before": len(old_rows), "records_after": len(new_rows),
              "duplicate_content_before": sum(n - 1 for n in old_counts.values()),
              "duplicate_content_after": sum(n - 1 for n in new_counts.values()),
              "provider_metadata_changed": old_meta != new_meta,
              "schema_changed": schema_changed,
              "observed_fields_changed": observed_fields_changed,
              "added": None, "removed": None, "corrected": None}
    affected = set()
    if all(key is not None for key, _, _ in old + new):
        def index(rows):
            result = {key: (content, day) for key, content, day in rows}
            if len(result) != len(rows):
                raise ValueError(f"Duplicate stable key: {name}")
            return result

        left, right = index(old), index(new)
        added = right.keys() - left.keys()
        removed = left.keys() - right.keys()
        corrected = {k for k in left.keys() & right.keys() if left[k] != right[k]}
        report.update(identity="provider_key", added=len(added), removed=len(removed), corrected=len(corrected))
        affected.update(left[k][1] for k in removed | corrected)
        affected.update(right[k][1] for k in added | corrected)
        changed = bool(added or removed or corrected)
        # Provider row IDs can be regenerated after a bulk reload. Never
        # classify a change of identity alone as new breaks.
        if name == "water_breaks" and (added or removed):
            if old_counts == new_counts:
                changed = False
                report.update(identity="provider_key_reassigned", added=0, removed=0, corrected=0)
                affected.clear()
            elif added and removed:
                report["identity_review_required"] = True
    else:
        if name != "water_breaks":
            raise ValueError(f"Missing stable identity: {name}")
        vanished = old_counts - new_counts
        appeared = new_counts - old_counts
        report.update(identity="content_multiset",
                      unmatched_before=sum(vanished.values()), unmatched_after=sum(appeared.values()))
        affected.update(day for _, content, day in old if content in vanished)
        affected.update(day for _, content, day in new if content in appeared)
        changed = bool(vanished or appeared)
        if changed:
            report["identity_review_required"] = True
    report["affected_dates"] = sorted(day for day in affected if day is not None)
    report["unknown_affected_dates"] = name == "water_breaks" and changed and None in affected
    review = (schema_changed or observed_fields_changed
              or report.get("identity_review_required", False) or report["unknown_affected_dates"])
    if review:
        report["status"] = "REVIEW_REQUIRED"
    else:
        report["status"] = "CHANGED" if changed else "UNCHANGED"
    return report


def compare_captures(before_manifest: Path, after_manifest: Path):
    before_stamp, before = read_capture(before_manifest)
    after_stamp, after = read_capture(after_manifest)
    if before_stamp >= after_stamp or before.keys() != after.keys():
        raise ValueError("Expected two chronological captures of the same source set")
    reports = {name: compare_source(name, before[name], after[name]) for name in sorted(before)}
    for name, (entry, _) in after.items():
        reports[name]["candidate_sha256"] = entry.get("sha256", entry.get("combined_sha256"))
    review = any(r["status"] == "REVIEW_REQUIRED" for r in reports.values())
    changed = any(r["status"] == "CHANGED" for r in reports.values())
    status = "REVIEW_REQUIRED" if review else "CHANGED" if changed else "UNCHANGED"
    return {"before": before_stamp, "after": after_stamp,
            "before_manifest_sha256": hashlib.sha256(before_manifest.read_bytes()).hexdigest(),
            "after_manifest_sha256": hashlib.sha256(after_manifest.read_bytes()).hexdigest(),
            "status": status, "downstream_required": status == "CHANGED", "sources": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New local comparison report; never overwrite")
    args = parser.parse_args()
    report = compare_captures(args.before, args.after)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["status"])
    if report["status"] == "REVIEW_REQUIRED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
