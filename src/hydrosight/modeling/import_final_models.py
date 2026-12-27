"""Package and register the original Notebook 13 final estimators without fitting.

Prepare only in a compatible scientific environment. Publish only to the local
MLflow server, using the unchanged tracking interface. No holdout is re-evaluated.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import platform
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir, mkdtemp
from urllib.parse import urlsplit
import shutil

if __package__:
    from . import import_experiments as development
else:
    import import_experiments as development

SCHEMA = "hydrosight.nb13.final.v1"
EXPERIMENT = "HYDROSIGHT / Notebook 13 - Holdout"
MLFLOW_VERSION = "3.8.1"
CANDIDATES = {
    "XGB E16": {
        "registry": "hydrosight-xgboost", "slug": "XGB_E16", "role": "primary_candidate",
        "features": 20,
        "filename": "adcfcab34a8bd987c52819806e441a00fbef225876f8c06ab1bf08ccae8b998e.joblib",
        "sha256": "87522aef55dfce2c6652f1a44200ea45ec0afa4d65acefdf1c31a87165bc279e",
    },
    "RF E13": {
        "registry": "hydrosight-random-forest", "slug": "RF_E13", "role": "reference_candidate",
        "features": 21,
        "filename": "df0e8906868218fac65885c8b7fe8d197e0be2981887c67e2a0932202a17daaf.joblib",
        "sha256": "d16150f6063bf97c830cfd8b3062eb13cbcdff831011c2da39e094ae85e1020a",
    },
}
EVIDENCE_FILES = {
    "canonical_annual.parquet", "canonical_metrics.parquet", "canonical_selected.parquet",
    "historical_annual.parquet", "historical_metrics.parquet", "historical_report.parquet",
    "historical_selected.parquet", "prediction_parity.parquet",
}
MANIFEST = "validation_manifest.json"
IMPORT_TAG = development.IMPORT_TAG
EVIDENCE_TAG = development.EVIDENCE_TAG
sha256_file = development.sha256_file
digest = development.digest


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_hash(path, expected):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError(f"Missing or invalid SHA-256: {path.name}")


def verify_sources(models_dir, evidence_dir, development_manifest):
    """Verify the original bytes and historical feature contracts before any writes."""
    models_dir, evidence_dir = Path(models_dir), Path(evidence_dir)
    validation = read_json(evidence_dir / MANIFEST)
    if validation["status"] != "PASS" or validation["canonical_pipeline_commit"] != "6244776":
        raise ValueError("Expected the approved canonical parity evidence.")
    if validation["holdout"] != {
        "rows": 47804, "first_reference": "2024-01-01 00:00:00",
        "last_reference": "2025-07-01 00:00:00",
    }:
        raise ValueError("Unexpected holdout population.")
    hashes = validation["evidence_artifacts"]
    if set(hashes) != EVIDENCE_FILES:
        raise ValueError("Expected the eight original Parquet files.")
    for filename, expected in hashes.items():
        verify_hash(evidence_dir / filename, expected)
    hashes = {**hashes, MANIFEST: sha256_file(evidence_dir / MANIFEST)}

    dev = read_json(development_manifest)
    if dev["schema"] != development.SCHEMA:
        raise ValueError("Unexpected development manifest schema.")
    entries = {entry["name"]: entry for entry in dev["runs"]}
    expected_names = {f"{family} E{study:02}" for family in ("RF", "XGB")
                      for study in (0, 13, 16, 21)}
    if len(dev["runs"]) != 8 or set(entries) != expected_names:
        raise ValueError("Expected all eight development experiments.")
    for name, candidate in CANDIDATES.items():
        verify_hash(models_dir / candidate["filename"], candidate["sha256"])
        parity = validation["model_parity"][name]
        entry = entries[name]
        if (parity["retrained"] is not False
                or not all(parity[key] is True for key in (
                    "selected_sectors_preserved", "aggregate_metrics_preserved",
                    "annual_metrics_preserved"
                ))
                or parity["predictions"] != validation["holdout"]["rows"]
                or parity["max_absolute_difference"] > parity["absolute_tolerance"]
                or parity["features"] != candidate["features"]
                or len(parity["feature_names"]) != candidate["features"]
                or len(set(parity["feature_names"])) != candidate["features"]
                or parity["feature_names"] != entry["features"]
                or entry["signature"] != dev["signature"]
                or entry["panel_sha256"] != dev["panel_sha256"]):
            raise ValueError(f"Historical contract mismatch: {name}")
    return validation, hashes, dev, entries


def scientific_environment(validation):
    """Require the validated package versions, Python minor and architecture."""
    expected = validation["environment"]
    packages = {
        "scikit-learn": expected["scikit_learn"], "xgboost": expected["xgboost"],
        "numpy": expected["numpy"], "pandas": expected["pandas"], "joblib": expected["joblib"],
        "mlflow": MLFLOW_VERSION,
    }
    actual = {package: metadata.version(package) for package in packages}
    if actual != packages:
        raise ValueError(f"Expected scientific versions {packages}; found {actual}.")
    if platform.machine() != expected["platform"] or (
        platform.python_version_tuple()[:2] != tuple(expected["python"].split(".")[:2])
    ):
        raise ValueError("Use the validated x86_64 Python 3.13 environment.")
    actual.update({p: metadata.version(p) for p in ("scipy", "pyarrow", "cloudpickle")})
    return {"python": platform.python_version(), "platform": platform.machine(),
            "packages": actual}


def tree_hashes(folder):
    """Fingerprint every packaged model file, including MLmodel and dependencies."""
    folder = Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError(f"Missing or invalid model directory: {folder}")
    paths = sorted(folder.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Symbolic links are not allowed in model packages.")
    hashes = {path.relative_to(folder).as_posix(): sha256_file(path)
              for path in paths if path.is_file()}
    if "MLmodel" not in hashes or "requirements.txt" not in hashes:
        raise ValueError("Incomplete MLflow package.")
    return hashes


def read_holdout_metrics(evidence_dir):
    """Read the preserved pooled metrics. Do not access labels or evaluate a model."""
    import pandas as pd

    evidence_dir = Path(evidence_dir)
    historical = pd.read_parquet(evidence_dir / "historical_metrics.parquet")
    canonical = pd.read_parquet(evidence_dir / "canonical_metrics.parquet")
    pd.testing.assert_frame_equal(historical, canonical, check_exact=True)
    table = canonical.set_index("candidate")
    if not table.index.is_unique:
        raise ValueError("Duplicate holdout candidates.")
    columns = ("recall_pct", "precision_pct", "average_precision_pct", "f1_pct",
               "tp", "fp", "fn", "tn", "selected")
    if not set(columns) <= set(table.columns):
        raise ValueError("Unexpected saved holdout metric schema.")
    best_baseline = float(table.loc[["B01", "B02", "B03", "B04"], "recall_pct"].max())
    metrics = {}
    for name in CANDIDATES:
        row = table.loc[name]
        values = {f"holdout_{column}": float(row[column]) for column in columns}
        values["holdout_gain_vs_best_baseline_pp"] = float(row["recall_pct"]) - best_baseline
        if (not all(math.isfinite(v) for v in values.values())
                or any(not 0 <= values[f"holdout_{column}"] <= 100
                       for column in columns[:4])
                or any(values[f"holdout_{column}"] < 0 or not values[f"holdout_{column}"].is_integer()
                       for column in columns[4:])
                or sum(values[f"holdout_{column}"] for column in ("tp", "fp", "fn", "tn")) != 47804
                or values["holdout_tp"] + values["holdout_fp"] != values["holdout_selected"]):
            raise ValueError(f"Invalid preserved holdout metrics: {name}")
        metrics[name] = values
    return metrics


def package_estimator(source, name, entry, sample, output, environment, tolerance):
    """Save a native MLflow flavor and verify deserialized probabilities on real development rows."""
    import joblib
    import numpy as np
    import mlflow.sklearn
    import mlflow.xgboost
    from mlflow.models import infer_signature
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    source = Path(source)
    # Only load the known, previously inspected cache artifact after its hash is verified.
    verify_hash(source, CANDIDATES[name]["sha256"])
    payload = joblib.load(source)
    if payload["signature"] != source.stem:
        raise ValueError(f"Cache signature mismatch: {name}")
    estimator = payload["estimator"]
    is_xgb = name.startswith("XGB")
    if not isinstance(estimator, XGBClassifier if is_xgb else RandomForestClassifier):
        raise ValueError(f"Unexpected estimator type: {name}")
    if (list(estimator.feature_names_in_) != entry["features"]
            or list(estimator.classes_) != [0, 1]):
        raise ValueError(f"Unexpected estimator feature order or classes: {name}")
    original_parameters = estimator.get_params(deep=True)
    for key, expected in entry["source_metadata"]["params"].items():
        if original_parameters.get(key) != expected:
            raise ValueError(f"Final estimator differs from development winner: {name}, {key}")

    if is_xgb:
        estimator.set_params(device="cpu", n_jobs=1)
    before = estimator.predict_proba(sample)
    labels = estimator.predict(sample)
    requirements = [f"{package}=={version}"
                    for package, version in environment["packages"].items()]
    options = dict(path=str(output), signature=infer_signature(sample, labels),
                   pip_requirements=requirements)
    if is_xgb:
        mlflow.xgboost.save_model(estimator, model_format="ubj", **options)
        loaded = mlflow.xgboost.load_model(str(output))
        loaded.set_params(device="cpu", n_jobs=1)
    else:
        mlflow.sklearn.save_model(estimator, serialization_format="cloudpickle", **options)
        loaded = mlflow.sklearn.load_model(str(output))
    if list(loaded.feature_names_in_) != entry["features"] or list(loaded.classes_) != [0, 1]:
        raise ValueError(f"Reloaded model contract mismatch: {name}")
    after = loaded.predict_proba(sample)
    np.testing.assert_allclose(after, before, rtol=0, atol=tolerance)
    np.testing.assert_array_equal(loaded.predict(sample), labels)
    verify_hash(source, CANDIDATES[name]["sha256"])
    return {"sample_rows": len(sample), "max_absolute_difference": float(np.max(np.abs(after-before))),
            "absolute_tolerance": tolerance, "status": "PASS",
            "inference_method": "predict_proba", "positive_class": 1,
            "device": "cpu", "pyfunc_output": "class_prediction"}


def prepare(models_dir, evidence_dir, development_manifest, panel_path, output):
    """Package both original models offline. Commit the directory only after both pass."""
    import numpy as np
    import pandas as pd

    models_dir, evidence_dir, output = map(Path, (models_dir, evidence_dir, output))
    validation, hashes, dev, entries = verify_sources(models_dir, evidence_dir, development_manifest)
    environment = scientific_environment(validation)
    verify_hash(panel_path, dev["panel_sha256"])
    panel = pd.read_parquet(panel_path)
    metrics = read_holdout_metrics(evidence_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(mkdtemp(prefix=".nb13-final-", dir=output.parent))
    try:
        runs = {}
        for name, candidate in CANDIDATES.items():
            entry = entries[name]
            model_dir = temporary / candidate["slug"] / "model"
            model_dir.parent.mkdir()
            sample = panel.iloc[np.linspace(0, len(panel)-1, min(64, len(panel)), dtype=int)][entry["features"]]
            parity = package_estimator(models_dir / candidate["filename"], name, entry, sample,
                                       model_dir, environment,
                                       validation["model_parity"][name]["absolute_tolerance"])
            runs[name] = {
                "source_sha256": candidate["sha256"],
                "development_evidence_sha256": digest(entry),
                "features": entry["features"], "parameters": entry["parameters"],
                "metrics": metrics[name], "package_files": tree_hashes(model_dir),
                "package_parity": parity,
            }
            print(f"PASS: {name}: package and prediction round-trip verified.")
        verify_hash(panel_path, dev["panel_sha256"])
        bundle = {"schema": SCHEMA, "evidence_files": hashes,
                  "development_manifest_sha256": sha256_file(development_manifest),
                  "panel_sha256": dev["panel_sha256"], "environment": environment, "runs": runs}
        (temporary / "bundle.json").write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"PASS: Both model packages saved to {output}. No training or holdout evaluation.")


def verify_bundle(bundle_dir, models_dir, evidence_dir, development_manifest):
    """Validate the transferred package and original local artifacts before publication."""
    bundle_dir = Path(bundle_dir)
    validation, hashes, dev, entries = verify_sources(models_dir, evidence_dir, development_manifest)
    bundle = read_json(bundle_dir / "bundle.json")
    if (bundle["schema"] != SCHEMA or bundle["evidence_files"] != hashes
            or bundle["development_manifest_sha256"] != sha256_file(development_manifest)
            or bundle["panel_sha256"] != dev["panel_sha256"]
            or set(bundle["runs"]) != set(CANDIDATES)
            or bundle["environment"]["platform"] != validation["environment"]["platform"]
            or bundle["environment"]["python"].split(".")[:2] != validation["environment"]["python"].split(".")[:2]
            or any(bundle["environment"]["packages"].get(package) != version for package, version in {
                "scikit-learn": validation["environment"]["scikit_learn"],
                "xgboost": validation["environment"]["xgboost"],
                "numpy": validation["environment"]["numpy"],
                "pandas": validation["environment"]["pandas"],
                "joblib": validation["environment"]["joblib"],
                "mlflow": MLFLOW_VERSION,
            }.items())):
        raise ValueError("Bundle provenance mismatch.")
    for name, candidate in CANDIDATES.items():
        entry, run = entries[name], bundle["runs"][name]
        parity = run["package_parity"]
        if (run["source_sha256"] != candidate["sha256"]
                or run["development_evidence_sha256"] != digest(entry)
                or run["features"] != entry["features"] or run["parameters"] != entry["parameters"]
                or parity["status"] != "PASS"
                or parity["sample_rows"] < 1
                or parity["inference_method"] != "predict_proba"
                or parity["positive_class"] != 1
                or any(not math.isfinite(float(value)) for value in run["metrics"].values())
                or not 0 <= parity["max_absolute_difference"] <= validation["model_parity"][name]["absolute_tolerance"]
                or tree_hashes(bundle_dir / candidate["slug"] / "model") != run["package_files"]):
            raise ValueError(f"Invalid transferred model package: {name}")
    return validation, bundle, entries


def development_run(tracker, experiment_id, entry):
    identity = digest([development.SCHEMA, entry["signature"], entry["name"], entry["source_sha256"]])
    run = tracker.find_import(experiment_id, identity)
    if (run is None or run.info.status != "FINISHED"
            or run.data.tags.get(EVIDENCE_TAG) != digest(entry)):
        raise ValueError(f"Missing or inconsistent historical development run: {entry['name']}")
    return run.info.run_id


def registered_version(tracker, name, import_id, run_id, source, tags):
    """Recover the version after an interrupted registry call; never create a duplicate."""
    versions, token = [], None
    while True:
        page = tracker.client.search_model_versions(f"name = '{name}'", page_token=token)
        versions.extend(page)
        token = getattr(page, "token", None)
        if not token:
            break
    matched = [version for version in versions
               if version.tags.get(IMPORT_TAG) == import_id or version.run_id == run_id]
    if len(matched) > 1:
        raise RuntimeError(f"Duplicate model versions detected: {name}")
    if matched:
        version = matched[0]
        if (version.run_id != run_id or version.tags.get(IMPORT_TAG) != import_id
                or any(version.tags.get(key) != str(value) for key, value in tags.items())):
            raise RuntimeError(f"Conflicting registry version: {name}")
        action = "SKIP"
    else:
        version = tracker.register_model(name, source, run_id, tags=tags)
        action = "REGISTERED"
    version = tracker.client.get_model_version(name, version.version)
    if version.status != "READY":
        raise RuntimeError(f"Registry version is not READY: {name}/{version.version}: {version.status}")
    artifact_uri = tracker.client.get_run(run_id).info.artifact_uri.rstrip("/") + "/model"
    if (version.run_id != run_id or version.source not in (source, artifact_uri)
            or any(version.tags.get(key) != str(value) for key, value in tags.items())):
        raise RuntimeError(f"Registry provenance mismatch: {name}/{version.version}")
    print(f"{action}: {name} version {version.version}")
    return str(version.version)


def verify_remote_artifacts(tracker, run_id, candidate, run, bundle):
    """Download and compare model, original cache, and evidence before registration."""
    with TemporaryDirectory() as temp:
        target = Path(temp)
        model = Path(tracker.client.download_artifacts(run_id, "model", str(target)))
        if tree_hashes(model) != run["package_files"]:
            raise ValueError("Remote model package hash mismatch.")
        original = Path(tracker.client.download_artifacts(run_id, "original", str(target)))
        verify_hash(original / candidate["filename"], candidate["sha256"])
        evidence = Path(tracker.client.download_artifacts(run_id, "evidence", str(target)))
        for filename, expected in bundle["evidence_files"].items():
            verify_hash(evidence / filename, expected)
        source = Path(tracker.client.download_artifacts(run_id, "bundle.json", str(target)))
        if read_json(source) != bundle:
            raise ValueError("Remote bundle manifest mismatch.")


def publish(tracker, bundle_dir, models_dir, evidence_dir, development_manifest):
    """Publish verified holdout runs and model versions, without assigning aliases."""
    bundle_dir, models_dir, evidence_dir = map(Path, (bundle_dir, models_dir, evidence_dir))
    validation, bundle, entries = verify_bundle(bundle_dir, models_dir, evidence_dir, development_manifest)
    historical = tracker.client.get_experiment_by_name(development.EXPERIMENT)
    if historical is None or historical.lifecycle_stage != "active":
        raise ValueError("The historical development experiment must already exist.")
    links = {name: development_run(tracker, historical.experiment_id, entries[name])
             for name in CANDIDATES}
    experiment_id = tracker.get_or_create_experiment(EXPERIMENT)
    versions = {}
    for name, candidate in CANDIDATES.items():
        run = bundle["runs"][name]
        # Identify the original scientific result, not the timestamped MLflow package.
        import_id = digest([SCHEMA, name, candidate["sha256"], bundle["evidence_files"][MANIFEST],
                            run["development_evidence_sha256"]])
        package_hash = digest(run["package_files"])
        evidence_hash = digest(run)
        tags = {IMPORT_TAG: import_id, EVIDENCE_TAG: evidence_hash,
                "hydrosight.phase": "holdout", "hydrosight.candidate": name,
                "hydrosight.role": candidate["role"],
                "hydrosight.development_run_id": links[name],
                "hydrosight.original_sha256": candidate["sha256"],
                "hydrosight.model_package_sha256": package_hash,
                "hydrosight.validation_manifest_sha256": bundle["evidence_files"][MANIFEST],
                "hydrosight.panel_sha256": bundle["panel_sha256"],
                "hydrosight.modeling_commit": validation["modeling_commit"],
                "hydrosight.canonical_pipeline_commit": validation["canonical_pipeline_commit"],
                "hydrosight.approval": "not_approved", "hydrosight.retrained": "false"}
        previous = tracker.find_import(experiment_id, import_id)
        if previous is not None:
            if (previous.info.status != "FINISHED"
                    or any(previous.data.tags.get(key) != str(value) for key, value in tags.items())):
                raise RuntimeError(f"Incomplete or conflicting import: {name}. Inspect before retrying.")
            run_id = previous.info.run_id
            verify_remote_artifacts(tracker, run_id, candidate, run, bundle)
            print(f"SKIP RUN: {name}: {run_id}")
        else:
            with tracker.run(experiment_id, name, tags=tags) as run_id:
                tracker.log_parameters(run_id, {**run["parameters"], "feature_count": len(run["features"])})
                tracker.log_metrics(run_id, run["metrics"])
                tracker.log_artifacts(run_id, bundle_dir / candidate["slug"] / "model", artifact_path="model")
                tracker.log_artifact(run_id, models_dir / candidate["filename"], artifact_path="original")
                for filename in bundle["evidence_files"]:
                    tracker.log_artifact(run_id, evidence_dir / filename, artifact_path="evidence")
                tracker.log_artifact(run_id, bundle_dir / "bundle.json")
                verify_remote_artifacts(tracker, run_id, candidate, run, bundle)
            print(f"IMPORTED RUN: {name}: {run_id}")
        versions[name] = registered_version(tracker, candidate["registry"], import_id, run_id,
                                            f"runs:/{run_id}/model", tags)
    print(f"PASS: {versions}. No aliases or production promotion.")
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify", "publish"))
    parser.add_argument("--models-dir", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--development-manifest", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--verified-bundle-sha256")
    args = parser.parse_args()
    inputs = (args.models_dir, args.evidence_dir, args.development_manifest)
    if args.command == "prepare":
        if args.panel is None:
            parser.error("prepare requires --panel")
        prepare(*inputs, args.panel, args.bundle)
    elif args.command == "verify":
        _, bundle, _ = verify_bundle(args.bundle, *inputs)
        expected_metrics = read_holdout_metrics(args.evidence_dir)
        if any(bundle["runs"][name]["metrics"] != values for name, values in expected_metrics.items()):
            raise ValueError("Bundle metrics differ from the original holdout evidence.")
        print("PASS: Local original artifacts, holdout metrics and both transferred MLflow packages verified.")
        print(f"Bundle SHA-256: {sha256_file(args.bundle / 'bundle.json')}")
    else:
        if (not args.verified_bundle_sha256
                or sha256_file(args.bundle / "bundle.json") != args.verified_bundle_sha256):
            raise ValueError("Run verify first and pass its exact bundle SHA-256.")
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if not uri or urlsplit(uri).scheme not in ("http", "https") or urlsplit(uri).hostname not in (
            "localhost", "127.0.0.1", "::1"
        ):
            raise ValueError("Set MLFLOW_TRACKING_URI to the local server.")
        if __package__:
            from .tracking import Tracking
        else:
            from tracking import Tracking
        with (Path(gettempdir()) / "hydrosight-nb13-final-import.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            publish(Tracking(tracking_uri=uri), args.bundle, *inputs)


if __name__ == "__main__":
    main()
