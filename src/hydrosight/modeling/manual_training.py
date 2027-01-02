"""Manual native CatBoost fit and staging; no research CV, promotion or deployment."""
import argparse
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from . import config, readiness, training
from .operational import _git, _hash, _lock, _write_json, load_catboost
from hydrosight.source_snapshots import approved_sources

NAME = config.OPERATIONAL_CATBOOST
WINDOW_MONTHS = 192
PANEL = "data/pipeline/feature_engineering_v4/features.parquet"
DATA_INPUTS = (
    PANEL,
    "data/pipeline/feature_engineering_v4/validation_report.json",
    "data/pipeline/feature_engineering/features.parquet",
    "data/pipeline/feature_engineering/validation_report.json",
    "data/pipeline/break_history/breaks_by_sector_month.csv",
    "data/pipeline/preprocessed/weather.jsonl",
    "data/pipeline/spatial_relationships/sector_summary.jsonl",
    "data/processed/spatial_grid.geojson",
    "data/processed/spatial_grid.geojson.dvc",
    "data/processed/spatial_grid_manifest.json",
)


def _fingerprint(root):
    """Record actual materialized bytes, independently of the committed lock digest."""
    sources = approved_sources(root)
    paths = set(DATA_INPUTS) | {"dvc.lock", "dvc.yaml", "uv.lock", "pyproject.toml", ".python-version"}
    for source in sources.values():
        paths.update(str(p.relative_to(root)) for p in (source.path, source.manifest))
    return {name: _hash(root / name) for name in sorted(paths)}


def _verify_locked_dependencies(root, inputs):
    """Check directly pinned data bytes, excluding the historical training stage."""
    stages = yaml.safe_load((root / "dvc.lock").read_text())["stages"]
    verified = set()
    for stage, spec in stages.items():
        if stage == "operational_training":
            continue
        for entry in spec.get("deps", []) + spec.get("outs", []):
            name = entry["path"]
            if name not in inputs or not name.startswith("data/"):
                continue
            path = root / name
            if entry.get("hash") != "md5" or not path.is_file():
                raise ValueError(f"Expected a directly locked input file: {name}")
            with path.open("rb") as stream:
                actual = file_digest(stream, "md5").hexdigest()
            if actual != entry["md5"] or path.stat().st_size != entry["size"]:
                raise ValueError(f"Input differs from reviewed DVC lock: {name}")
            verified.add(name)
    required = {DATA_INPUTS[i] for i in (2, 3, 4, 5, 6, 7, 9)}
    if not required.issubset(verified):
        raise ValueError("Missing direct DVC input pins.")
    return sorted(verified)


def select_training_rows(panel, checked):
    """Take only the available mature references in the trailing 192-month interval."""
    columns = list(config.final_candidate_features(NAME))
    if (not panel.columns.is_unique or
            [c for c in panel if c not in config.EXCLUDED_COLUMNS] != columns):
        raise ValueError("Unexpected predictor order.")
    dates = panel[config.REFERENCE_DATE]
    last = pd.Timestamp(checked["last_reference"])
    label_end = pd.Timestamp(checked["label_window_end"])
    count = checked["sectors"]
    if (checked["data_checks"] != "PASS" or checked["horizon_months"] != 6
            or last + pd.DateOffset(months=5) + pd.offsets.MonthEnd() != label_end
            or len(panel) != checked["rows"] or count <= 0 or panel.empty
            or not pd.api.types.is_datetime64_any_dtype(dates) or dates.dt.tz is not None
            or dates.isna().any() or not dates.dt.is_month_start.all()
            or not dates.eq(dates.dt.normalize()).all() or dates.max() != last
            or panel[list(config.ROW_KEY)].isna().any().any()
            or panel.duplicated(list(config.ROW_KEY)).any()
            or panel[config.SECTOR_ID].nunique() != count
            or not dates.value_counts().eq(count).all()
            or dates.nunique() != checked["months"]
            or dates.nunique() != len(pd.date_range(dates.min(), last, freq="MS"))
            or not panel[config.TARGET].isin([0, 1]).all()):
        raise ValueError("Panel differs from the checked mature calendar.")
    start = last - pd.DateOffset(months=WINDOW_MONTHS - 1)
    selected = panel.loc[dates.ge(start)].sort_values(
        [config.REFERENCE_DATE, config.SECTOR_ID]).reset_index(drop=True)
    x = selected[columns]
    y = selected[config.TARGET]
    if (any(t.kind not in "iuf" for t in x.dtypes)
            or not np.isfinite(x.to_numpy(dtype=float)).all() or set(y) != {0, 1}):
        raise ValueError("Training requires finite ordered predictors and both target classes.")
    return x, y, {
        "requested_months": WINDOW_MONTHS,
        "window_start": start.date().isoformat(),
        "first_reference": selected[config.REFERENCE_DATE].min().date().isoformat(),
        "last_reference": last.date().isoformat(),
        "actual_months": int(selected[config.REFERENCE_DATE].nunique()),
        "rows": len(selected), "positive_rows": int(y.sum()),
        "label_window_end": label_end.date().isoformat(),
    }


def _fit_bundle(panel, checked, directory, provenance):
    """Fit exactly once and verify the same native bytes before completing the bundle."""
    x, y, window = select_training_rows(panel, checked)
    model = training.fit_estimator(training.build_final_estimator(NAME, n_jobs=1), x, y, NAME)
    path = directory / "catboost.cbm"
    model.save_model(str(path), format="cbm")
    restored = load_catboost(path.read_bytes())
    expected = training.positive_probability(model, x)
    actual = training.positive_probability(restored, x)
    if not np.array_equal(expected, actual):
        raise ValueError("Native reload changed training-row probabilities.")
    # In-sample diagnostics only: no holdout, no selection, no approval.
    from sklearn.metrics import log_loss
    manifest = {
        "schema_version": 1, "run_id": uuid4().hex, "candidate": NAME,
        "model_file": path.name, "model_sha256": _hash(path),
        "parameters": config.final_candidate_parameters(NAME, n_jobs=1),
        "features": [{"name": name, "dtype": str(dtype)} for name, dtype in x.dtypes.items()],
        "history_lookback_months": config.V4_HISTORY[NAME], "training_window": window,
        "readiness": checked, "provenance": provenance,
        "diagnostics": {"scope": "training_rows_only", "log_loss": float(log_loss(y, actual)),
                        "native_reload_exact": True},
        "registry_version": None, "production_approved": False,
        "status": "native_bundle_verified",
    }
    _write_json(directory / "manifest.json", manifest)
    return manifest


def _manual_guard():
    if any(os.environ.get(key) for key in ("CI", "GITHUB_ACTIONS", "COLAB_RELEASE_TAG")):
        raise RuntimeError("Real operational training is manual only.")
    if os.environ.get("HYDROSIGHT_CONTAINER") != "1":
        raise RuntimeError("Use the locked HYDROSIGHT Docker workspace.")


def environment_provenance():
    """Record the relevant native runtime once for fit and staging."""
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: metadata.version(name) for name in
                         ("catboost", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow")}}


def verify_locked_environment(root):
    subprocess.run([sys.executable, str(root / "scripts/verify_environment.py")], check=True)


def prepare_manual_bundle(output):
    """Use a reviewed clean checkout; never fetch, reproduce DVC, or change data."""
    _manual_guard()
    root = readiness.features.PROJECT_ROOT.resolve()
    output = Path(output).resolve()
    if output.is_relative_to(root) or output.exists() or not output.parent.is_dir():
        raise ValueError("Choose a new output directory outside the checkout.")
    if _git(root, "status", "--porcelain"):
        raise ValueError("A clean reviewed checkout is required.")
    revision = _git(root, "rev-parse", "HEAD")
    verify_locked_environment(root)
    # Reserve this destination before fitting; a competing attempt cannot reuse it.
    reservation = output.with_name(output.name + ".training")
    with reservation.open("x"):
        pass
    try:
        with tempfile.TemporaryDirectory(prefix=".fit-", dir=output.parent) as folder:
            before = _fingerprint(root)
            verified = _verify_locked_dependencies(root, before)
            checked = readiness.check_checkout()
            panel = pd.read_parquet(root / PANEL)
            if before != _fingerprint(root):
                raise ValueError("Inputs changed during readiness checks.")
            staging = Path(folder) / "bundle"
            staging.mkdir()
            provenance = {
                "git_commit": revision, "inputs_sha256": before,
                "direct_dvc_pins_verified": verified,
                "environment": environment_provenance(),
            }
            manifest = _fit_bundle(panel, checked, staging, provenance)
            if (before != _fingerprint(root) or _git(root, "rev-parse", "HEAD") != revision
                    or _git(root, "status", "--porcelain")):
                raise ValueError("Checkout or inputs changed during fitting; bundle not released.")
            # Atomic directory arrival; do not overwrite a previous run.
            if output.exists():
                raise FileExistsError(output)
            staging.rename(output)
            return manifest
    finally:
        reservation.unlink()


def main(argv=None):
    from . import manual_registry

    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--manual-fit", action="store_true")
    action.add_argument("--resume-staging", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    _, state = manual_registry.manual_destination(args.tracking_uri, args.state_dir)
    # One manual writer shares the same private state directory on the Mac.
    with _lock(state / "manual-training.lock"):
        if args.manual_fit:
            result = prepare_manual_bundle(args.output)
            print(json.dumps({"run_id": result["run_id"], "model_sha256": result["model_sha256"],
                              "status": result["status"], "output": str(args.output)}, indent=2),
                  flush=True)
        report = manual_registry.stage_manual_bundle(args.output, tracking_uri=args.tracking_uri,
                                                     state_dir=state)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
