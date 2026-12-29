"""Compare reviewed DVC outputs with a forced reproduction; never publish or approve.

The lock supplies the output paths. Snapshot copies are temporary validation
evidence, not another dataset producer. Numeric differences are measured,
never rounded away or accepted by a tolerance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path

import yaml

MISSING = object()


def output_paths(lock: Path) -> list[Path]:
    stages = yaml.safe_load(lock.read_text(encoding="utf-8"))["stages"]
    paths = []
    # The reviewed lock also records local training, outside the data DAG.
    for name, stage in stages.items():
        if name == "operational_training":
            continue
        for output in stage.get("outs", []):
            path = Path(output["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe output path: {path}")
            paths.append(path)
    return sorted(set(paths))


def snapshot(root: Path, baseline: Path) -> None:
    if baseline.resolve().is_relative_to(root.resolve()):
        raise ValueError("Diagnostic baseline must be outside the checkout.")
    if any(baseline.iterdir()):
        raise ValueError("Diagnostic baseline directory must be empty.")
    shutil.copyfile(root / "dvc.lock", baseline / "dvc.lock")
    for path in output_paths(root / "dvc.lock"):
        source, dest = root / path, baseline / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest)
        else:
            shutil.copyfile(source, dest)
    print("PASS: independent copies of reviewed DVC outputs preserved", flush=True)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path: Path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line, parse_float=Decimal)
    elif path.suffix == ".json":
        yield json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    elif path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    else:
        raise ValueError(f"Unsupported structured artifact: {path.suffix}")


def is_number(value) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def finite_decimal(value):
    if not is_number(value):
        return None
    number = Decimal(str(value))
    return number if number.is_finite() else None


def record(differences, field, kind, row, delta=None):
    item = differences[field]
    item["counts"][kind] += 1
    if len(item["first_rows"]) < 3 and row not in item["first_rows"]:
        item["first_rows"].append(row)
    if delta is not None:
        item["max_absolute_numeric_difference"] = max(
            item["max_absolute_numeric_difference"], delta
        )


def compare_values(left, right, field, row, differences):
    if left is MISSING or right is MISSING:
        record(differences, field, "missing_field_or_record", row)
    elif type(left) is not type(right):
        record(differences, field, "type_change", row)
        a, b = finite_decimal(left), finite_decimal(right)
        if a is not None and b is not None and a != b:
            record(differences, field, "numeric_change", row, abs(a - b))
    elif isinstance(left, dict):
        if list(left) != list(right):
            record(differences, field, "field_order_or_keys_change", row)
        for key in left.keys() | right.keys():
            name = f"{field}.{key}" if field else key
            compare_values(left.get(key, MISSING), right.get(key, MISSING),
                           name, row, differences)
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            record(differences, field, "array_length_change", row)
        for a, b in zip_longest(left, right, fillvalue=MISSING):
            compare_values(a, b, field + "[]", row, differences)
    elif left != right:
        if isinstance(left, float) and math.isnan(left) and math.isnan(right):
            return
        a, b = finite_decimal(left), finite_decimal(right)
        if a is not None and b is not None:
            record(differences, field, "numeric_change", row, abs(a - b))
        else:
            record(differences, field, "value_change", row)


def compare_file(left: Path, right: Path) -> dict:
    result = {
        "reviewed_bytes": left.stat().st_size,
        "reproduced_bytes": right.stat().st_size,
        "reviewed_sha256": sha256(left),
        "reproduced_sha256": sha256(right),
    }
    result["bytes_equal"] = result["reviewed_sha256"] == result["reproduced_sha256"]
    if result["bytes_equal"]:
        return result
    if left.suffix == ".parquet":
        import pyarrow.parquet as pq

        a, b = pq.read_schema(left), pq.read_schema(right)
        result["parquet_schema_equal"] = a.equals(b, check_metadata=False)
        result["parquet_schema_with_metadata_equal"] = a.equals(b, check_metadata=True)
    differences = defaultdict(lambda: {
        "counts": defaultdict(int),
        "first_rows": [],
        "max_absolute_numeric_difference": Decimal(0),
    })
    left_rows = right_rows = changed_rows = 0
    for row, (a, b) in enumerate(zip_longest(rows(left), rows(right), fillvalue=MISSING), 1):
        left_rows += a is not MISSING
        right_rows += b is not MISSING
        # Short circuit ordinary identical records, but inspect all records in
        # changed files for field order and numeric type changes as well.
        before = sum(sum(v["counts"].values()) for v in differences.values())
        compare_values(a, b, "", row, differences)
        after = sum(sum(v["counts"].values()) for v in differences.values())
        changed_rows += after != before
    result.update(reviewed_records=left_rows, reproduced_records=right_rows,
                  changed_record_positions=changed_rows, fields=dict(sorted(differences.items())))
    return result


def artifact_files(root: Path, paths: list[Path]) -> set[Path]:
    files = set()
    for path in paths:
        source = root / path
        if source.is_dir():
            files.update(p.relative_to(root) for p in source.rglob("*") if p.is_file())
        elif source.is_file():
            files.add(path)
    return files


def compare(root: Path, baseline: Path) -> None:
    import platform
    import pandas
    import geopandas
    import shapely
    import pyproj
    import pyarrow
    import pyogrio

    print("DVC_DIAGNOSTIC_ENV", json.dumps({
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "pandas": pandas.__version__, "geopandas": geopandas.__version__,
        "shapely": shapely.__version__, "GEOS": shapely.geos_version_string,
        "pyproj": pyproj.__version__, "PROJ": pyproj.proj_version_str,
        "pyarrow": pyarrow.__version__, "pyogrio": pyogrio.__version__,
        "GDAL": pyogrio.__gdal_version__,
    }), flush=True)
    paths = output_paths(baseline / "dvc.lock")
    old_files, new_files = artifact_files(baseline, paths), artifact_files(root, paths)
    errors = []
    for path in sorted(old_files | new_files):
        try:
            if path not in old_files or path not in new_files:
                result = {"reviewed_exists": path in old_files, "reproduced_exists": path in new_files}
            else:
                result = compare_file(baseline / path, root / path)
            print("DVC_ARTIFACT_DIAGNOSTIC", json.dumps(
                {"path": str(path), **result}, default=str, sort_keys=True
            ), flush=True)
        except Exception as exc:
            errors.append(str(path))
            print(f"DIAGNOSTIC ERROR: {path}: {exc}", flush=True)
    print("DIAGNOSTIC ONLY: changed hashes are not approved or published.", flush=True)
    if errors:
        raise SystemExit(f"Incomplete artifact comparison: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["snapshot", "compare"])
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    if args.action == "snapshot":
        snapshot(root, args.baseline)
    else:
        compare(root, args.baseline)


if __name__ == "__main__":
    main()
