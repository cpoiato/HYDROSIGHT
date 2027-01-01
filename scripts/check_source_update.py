"""Check one reviewed acquisition manifest and capture only when required.

Run as PYTHONPATH=src python -m scripts.check_source_update. No DVC, approval,
training or scoring is started. A revision hint can defer a full capture only
within a bounded interval; only verified content comparison yields UNCHANGED.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import download_calgary_data as acquisition
from hydrosight.source_changes import compare_captures, read_capture

ROOT = Path(__file__).resolve().parents[1]


def check_update(baseline: Path, destination: Path, *, max_capture_age_hours: float = 24):
    if not 0 < max_capture_age_hours <= 24:
        raise ValueError("Full capture interval must be greater than zero and at most 24 hours")
    # Verify the previous capture bytes before using its metadata.
    stamp, sources = read_capture(baseline)
    age = (datetime.now(timezone.utc) -
           datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)).total_seconds()
    if age < 0:
        raise ValueError("Baseline timestamp is in the future")
    if "weather_history" in sources:
        raise ValueError("Historical-only acquisition requires separate review")
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Review directory must be outside the repository")
    destination.mkdir(parents=True, exist_ok=False)

    def persist(name, report):
        with (destination / name).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")

    probe = acquisition.probe_sources(baseline)
    persist("probe.json", probe)
    statuses = {row["status"] for row in probe["sources"].values()}
    if "PROBE_FAILED" in statuses:
        raise RuntimeError("Source probe failed; preserve the baseline and review probe.json")
    if statuses == {"UNCHANGED_HINT"} and age < max_capture_age_hours * 3600:
        result = {"status": "DEFERRED_HINT", "downstream_required": False,
                  "reason": "Provider revision hints matched; full capture is not yet due",
                  "baseline": stamp}
        persist("comparison.json", result)
        return result

    target = destination / "capture"
    command = [sys.executable, str(ROOT / "download_calgary_data.py"), "--capture-dir", str(target)]
    for name in sorted(sources):
        command.extend(["--source", name])
    subprocess.run(command, check=True, cwd=ROOT)
    manifests = list((target / "reports").glob("download_manifest_*.json"))
    if len(manifests) != 1:
        raise RuntimeError("Expected one successful immutable capture manifest")
    result = compare_captures(baseline, manifests[0])
    result["candidate_manifest"] = manifests[0].relative_to(destination).as_posix()
    persist("comparison.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-capture-age-hours", type=float, default=24)
    args = parser.parse_args()
    result = check_update(args.baseline, args.output_dir, max_capture_age_hours=args.max_capture_age_hours)
    print(result["status"])
    if result["status"] == "REVIEW_REQUIRED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
