"""Import verified Notebook 13 development searches, without fitting models.

Prepare in the scientific environment; publish in the isolated MLflow client.
The original NPZ files and panel are read-only. No holdout or estimator is used.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import pstdev
from tempfile import TemporaryDirectory, gettempdir
from urllib.parse import urlsplit

EXPERIMENT = "HYDROSIGHT / Notebook 13 - Development"
SCHEMA = "hydrosight.nb13.development.v1"
IMPORT_TAG = "hydrosight.import_id"
EVIDENCE_TAG = "hydrosight.evidence_sha256"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def require_close(actual, expected, name):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{name}: {actual} != {expected}")


def verify_search(info, recalls, n_iter):
    """Check the saved winner against its search table and saved probabilities."""
    search = info["search"]
    fields = ["params", "mean_test_score", "std_test_score", "rank_test_score"]
    fields += [f"split{fold - 1}_test_score" for fold in recalls]
    if any(len(search[key]) != n_iter for key in fields):
        raise ValueError(f"{info['name']}: incomplete search table.")
    means = search["mean_test_score"]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in means):
        raise ValueError(f"{info['name']}: invalid search scores.")
    best = max(range(n_iter), key=means.__getitem__)
    if search["params"][best] != info["params"] or search["rank_test_score"][best] != 1:
        raise ValueError(f"{info['name']}: saved parameters do not match the winner.")
    require_close(means[best], info["recall"], "Saved winner")
    require_close(sum(recalls.values()) / len(recalls), info["recall"], "Mean recall")
    require_close(pstdev(recalls.values()), search["std_test_score"][best], "Recall standard deviation")
    for fold, value in recalls.items():
        require_close(value, search[f"split{fold - 1}_test_score"][best], f"Fold {fold}")
    return best


def prepare(source_dir):
    """Reuse the Notebook 13 modules to verify every historical search."""
    from hydrosight.modeling import config, data_preparation, evaluation, shared_search

    source_dir = Path(source_dir)
    panel, panel_hash = shared_search.share_panel(source_dir)
    diameter = shared_search.DIAMETER
    data_preparation.validate_dataset(panel, "V3", extra_features=[diameter])
    base = panel.drop(columns=[*config.EXCLUDED_COLUMNS, *shared_search.SPATIAL,
                               diameter]).columns.tolist()
    folds = data_preparation.prepare_temporal_folds(
        panel[[*config.EXCLUDED_COLUMNS, *base]], version="V2"
    )
    validation = folds[5]
    n_iter = config.N_ITER_BY_VERSION["V3"]
    signature = shared_search.protocol(panel_hash, n_iter)
    entries = []
    for name in shared_search.JOBS:
        filename = name.replace(" ", "_") + ".npz"
        source_hash = sha256_file(source_dir / filename)
        _, scores, info = shared_search.read_result(source_dir, name, validation, signature)
        results = evaluation.prepare_prediction_results(validation, scores)
        selected = evaluation.select_top_sectors(results)
        recalls = evaluation.calculate_recall_top10(results, selected, verbose=False)
        mean = evaluation.mean_recall_top10(recalls)
        best = verify_search(info, recalls, n_iter)
        family, study = name.split()
        features = [*base, *shared_search.PANELS[study]]
        fixed = ({"random_state": config.RANDOM_STATE, "n_jobs": config.CPU_JOBS}
                 if family == "RF" else config.xgb_params(config.XGB_COMMON, device=info["device"]))
        parameters = {**fixed, **info["params"]}
        if family == "RF":
            search_space = config.rf_param_dist("V2")
            search_space["max_features"][-1] = len(features)
        else:
            search_space = config.XGB_PARAM_DIST
        metrics = {
            "cv_recall_top10_mean": mean,
            "cv_recall_top10_std": info["search"]["std_test_score"][best],
            **{f"cv_recall_top10_fold_{fold}": value for fold, value in recalls.items()},
        }
        if sha256_file(source_dir / filename) != source_hash:
            raise ValueError(f"{filename} changed during validation.")
        entry = {
            "name": name, "filename": filename, "source_sha256": source_hash,
            "panel_sha256": panel_hash, "signature": signature,
            "features": features, "parameters": parameters, "metrics": metrics,
            "search_trials": n_iter, "search_space": search_space, "source_metadata": info,
            "notebook": "src/hydrosight/eda/notebooks/13_model_development_v3.ipynb",
            "development_start": config.DEVELOPMENT_START,
            "development_end": config.DEVELOPMENT_END,
            "cv_parameters": config.CV_PARAMS,
            "selection_budget": config.SELECTION_BUDGET,
            "forecast_horizon_months": config.FORECAST_HORIZON,
            "metric_unit": "fraction",
        }
        entries.append(entry)
        print(f"PASS: {name}: {len(features)} features, {n_iter} trials, CV recall={mean:.4%}")
    if sha256_file(source_dir / "development.parquet") != panel_hash:
        raise ValueError("The development panel changed during validation.")
    return {"schema": SCHEMA, "panel_sha256": panel_hash, "signature": signature,
            "runs": entries}


def verify_manifest(source_dir, manifest):
    """Check all input hashes before creating any remote run."""
    source_dir = Path(source_dir)
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported import manifest.")
    if sha256_file(source_dir / "development.parquet") != manifest["panel_sha256"]:
        raise ValueError("Development panel hash mismatch.")
    entries = manifest["runs"]
    expected = {f"{family} E{study:02}" for family in ("RF", "XGB")
                for study in (0, 13, 16, 21)}
    if len(entries) != 8 or {e["name"] for e in entries} != expected:
        raise ValueError("Expected exactly the eight Notebook 13 candidates.")
    for entry in entries:
        filename = entry["name"].replace(" ", "_") + ".npz"
        if (entry["filename"] != filename
                or entry["panel_sha256"] != manifest["panel_sha256"]
                or entry["signature"] != manifest["signature"]
                or sha256_file(source_dir / filename) != entry["source_sha256"]):
            raise ValueError(f"Source identity mismatch: {filename}")


def publish(tracker, source_dir, manifest):
    """Import one immutable run per candidate. Never overwrite a completed run."""
    source_dir = Path(source_dir)
    verify_manifest(source_dir, manifest)
    experiment_id = tracker.get_or_create_experiment(EXPERIMENT)
    created, skipped = 0, 0
    for entry in manifest["runs"]:
        name = entry["name"]
        import_id = digest([SCHEMA, entry["signature"], name, entry["source_sha256"]])
        evidence_hash = digest(entry)
        previous = tracker.find_import(experiment_id, import_id)
        if previous is not None:
            if previous.info.status != "FINISHED":
                raise RuntimeError(
                    f"Incomplete import for {name}: {previous.info.run_id} "
                    f"({previous.info.status}). Inspect it before retrying."
                )
            if previous.data.tags.get(EVIDENCE_TAG) != evidence_hash:
                raise ValueError(f"Different evidence already registered for {name}.")
            print(f"SKIP: {name}: {previous.info.run_id}")
            skipped += 1
            continue
        tags = {
            IMPORT_TAG: import_id, EVIDENCE_TAG: evidence_hash,
            "hydrosight.phase": "development", "hydrosight.source": "notebook_13",
            "hydrosight.imported": "true",
            "hydrosight.candidate": name, "hydrosight.feature_count": len(entry["features"]),
            "hydrosight.panel_sha256": entry["panel_sha256"],
            "hydrosight.source_sha256": entry["source_sha256"],
            "hydrosight.search_signature": entry["signature"],
            **{f"source.{key}": entry["source_metadata"][key]
               for key in ("host", "device", "python", "sklearn", "xgboost")
               if key in entry["source_metadata"]},
        }
        with tracker.run(experiment_id, name, tags=tags) as run_id:
            tracker.log_parameters(run_id, entry["parameters"])
            tracker.log_metrics(run_id, entry["metrics"])
            with TemporaryDirectory() as temporary:
                evidence = Path(temporary) / "experiment.json"
                evidence.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
                tracker.log_artifact(run_id, evidence, artifact_path="evidence")
            tracker.log_artifact(run_id, source_dir / entry["filename"], artifact_path="source")
        created += 1
        print(f"IMPORTED: {name}: {run_id}")
    print(f"Complete: {created} created, {skipped} already imported.")
    return created, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "publish"))
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.manifest.exists():
            raise FileExistsError("Refusing to overwrite an existing manifest. Choose a new path.")
        manifest = prepare(args.source_dir)
        with args.manifest.open("x") as stream:
            json.dump(manifest, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"PASS: All eight searches verified. Manifest: {args.manifest}")
        return

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri or urlsplit(uri).scheme not in ("http", "https") or urlsplit(uri).hostname not in (
        "localhost", "127.0.0.1", "::1"
    ):
        raise ValueError("Set MLFLOW_TRACKING_URI to the local tracking server.")
    # Import only the lightweight client when called directly in .venv-mlflow.
    if __package__:
        from .tracking import Tracking
    else:
        from tracking import Tracking
    manifest = json.loads(args.manifest.read_text())
    lock_path = Path(gettempdir()) / "hydrosight-nb13-development-import.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(Tracking(tracking_uri=uri), args.source_dir, manifest)


if __name__ == "__main__":
    main()
