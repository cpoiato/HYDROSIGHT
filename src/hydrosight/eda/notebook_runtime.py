"""Read-only preparation for the exploratory notebooks."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

from hydrosight.source_snapshots import approved_sources

DERIVED_TARGETS = {
    "boundary": "data/processed/calgary_boundary.geojson.dvc",
    "grid": "data/processed/spatial_grid.geojson.dvc",
    "water_breaks": "data/pipeline/preprocessed",
    "pipes": "data/pipeline/preprocessed",
    "break_history": "data/pipeline/break_history",
    "spatial_relationships": "data/pipeline/spatial_relationships",
}
LOCKED_FILES = {
    "boundary": "data/processed/calgary_boundary.geojson",
    "grid": "data/processed/spatial_grid.geojson",
    "water_breaks": "data/pipeline/preprocessed/water_breaks.jsonl",
    "pipes": "data/pipeline/preprocessed/pipes.jsonl",
}


def assert_checkout(root: Path, commit: str) -> None:
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if actual != commit:
        raise RuntimeError("Git commit changed; restart the notebook.")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)


def prepare_notebook(root: Path, commit: str, *, source_keys, derived, credentials):
    """Pull recorded inputs; never reproduce or publish operational outputs."""
    root = root.resolve()
    assert_checkout(root, commit)
    if any(not credentials.get(key) for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")):
        raise ValueError("Missing read-only R2 credentials")
    targets = ["data/raw.dvc"] + [DERIVED_TARGETS[key] for key in derived]
    env = {**os.environ, **credentials}
    env.pop("AWS_SESSION_TOKEN", None)
    # Materialize each distinct target before requesting the next one.
    # A combined pull has failed in fresh Colab checkouts even when the
    # individual historical artifacts are available.
    for target in dict.fromkeys(targets):
        print(f"DVC pull: {target}", flush=True)
        subprocess.run(
            [sys.executable, "-m", "dvc", "pull", "-r", "r2", target],
            cwd=root, env=env, check=True,
        )
    sources = approved_sources(root, verify_files=True)
    lock = yaml.safe_load((root / "dvc.lock").read_text(encoding="utf-8"))
    deps = {entry["path"]: entry for stage in lock["stages"].values()
            for entry in stage.get("deps", [])}
    preprocess_deps = {entry["path"]: entry for entry in
                       lock["stages"]["preprocess"]["deps"]}
    for key in set(derived) & {"water_breaks", "pipes"}:
        source = sources[key].path
        relative = source.relative_to(root).as_posix()
        entry = preprocess_deps.get(relative)
        if entry is None or hashlib.md5(source.read_bytes()).hexdigest() != entry["md5"]:
            raise ValueError(f"Selected {key} differs from the locked pipeline. Reproduce first.")
    for key in derived:
        if key in LOCKED_FILES:
            relative = LOCKED_FILES[key]
            entry = deps.get(relative)
            if entry is None or hashlib.md5((root / relative).read_bytes()).hexdigest() != entry["md5"]:
                raise ValueError(f"Locked input does not match: {relative}")
    assert_checkout(root, commit)
    print("Git commit:", commit)
    for name in source_keys:
        source = sources[name]
        print(f"{name}: {source.path.relative_to(root)} | {source.manifest.name}")
    for package in ("dvc", "PyYAML", "numpy", "pandas", "geopandas", "shapely",
                    "matplotlib", "scikit-learn", "contextily"):
        print(f"{package}: {version(package)}")
    print("Python:", sys.version.split()[0])
    return sources
