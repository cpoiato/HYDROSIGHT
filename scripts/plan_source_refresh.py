"""Build a read-only DVC impact report from two immutable capture manifests."""
import argparse
import hashlib
import json
from graphlib import TopologicalSorter
from pathlib import Path

import yaml

from hydrosight.source_changes import compare_captures
from hydrosight.source_snapshots import PROJECT_ROOT, SOURCE_KEYS, approved_sources


def candidate_stages(changed, root=PROJECT_ROOT):
    """Propagate potentially changed preprocessing outputs through the data graph."""
    if not changed:
        return []
    stages = yaml.safe_load((root / "dvc.yaml").read_text())["stages"]
    outputs = stages["preprocess"]["outs"]
    if len(outputs) != 1:
        raise ValueError("Review preprocessing output layout")
    from hydrosight.main import PIPELINE_FILENAMES

    files = {"weather" if name == "weather_history" else name for name in changed}
    affected = {Path(outputs[0]) / PIPELINE_FILENAMES[name] for name in files}
    data = {name: spec for name, spec in stages.items()
            if name not in {"preprocess", "operational_training"}}
    dependencies = {}
    for name, spec in data.items():
        paths = set(map(Path, spec["deps"]))
        dependencies[name] = {producer for producer, upstream in data.items()
                              if any(Path(out) == dep or Path(out) in dep.parents
                                     for dep in paths for out in upstream["outs"])}
    planned = ["preprocess"]
    for name in TopologicalSorter(dependencies).static_order():
        if affected.intersection(map(Path, data[name]["deps"])) or dependencies[name].intersection(planned):
            planned.append(name)
    return planned


def plan(before, after, root=PROJECT_ROOT):
    comparison = compare_captures(before, after)
    pins = approved_sources(root)
    sources = comparison["sources"]
    selection = {}
    for key, source in SOURCE_KEYS.items():
        if source not in sources:
            continue
        pin = pins[key]
        digest = sources[source]["candidate_sha256"]
        relation = "UNKNOWN" if not pin.sha256 else (
            "IDENTICAL" if pin.sha256 == digest else "DIFFERENT_BYTES")
        selection[source] = dict(snapshot=pin.snapshot_utc, records=pin.records,
                                 sha256=pin.sha256, candidate_sha256=digest, relation=relation)
    changed = [name for name, delta in comparison["sources"].items()
               if delta["status"] == "CHANGED"]
    candidates = candidate_stages(changed, root) if comparison["downstream_required"] else []
    return {"comparison": comparison, "approved_input_comparison": selection,
            "candidate_stages": candidates, "execution_authorized": False,
            "lock_sha256": hashlib.sha256((root / "dvc.lock").read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = plan(args.before, args.after)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["comparison"]["status"])
    if report["comparison"]["status"] == "REVIEW_REQUIRED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
