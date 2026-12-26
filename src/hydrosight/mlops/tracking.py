"""Tracking infrastructure acceptance and reproducible dataset provenance.

No model is trained or registered here. MLflow is the sole tracking authority.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collect_provenance(root: Path) -> dict:
    """Use only the actual reviewed canonical dataset, never a fabricated input."""
    import pandas as pd
    import pyarrow.parquet as pq
    from hydrosight.source_snapshots import approved_sources

    root = root.resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=root, check=True)
    if json.loads(subprocess.check_output(["dvc", "status", "--json"], cwd=root, text=True)):
        raise RuntimeError("DVC data must be current; retrieve reviewed data before tracking.")
    approved_sources(root, verify_files=True)
    feature_path = root / "data/pipeline/feature_engineering/features.parquet"
    parquet = pq.ParquetFile(feature_path)
    columns = parquet.schema_arrow.names
    predictors = [name for name in columns if name not in {"cell_id", "reference_date", "target_6m"}]
    if len(predictors) != 16 or len(columns) != 19 or parquet.metadata.num_rows <= 0:
        raise RuntimeError("Unexpected canonical feature contract.")
    dates = pd.to_datetime(pd.read_parquet(feature_path, columns=["reference_date"])["reference_date"])
    return {
        "purpose": "tracking-infrastructure-acceptance",
        "git_commit": commit,
        "dvc_lock_sha256": sha256_file(root / "dvc.lock"),
        "feature_sha256": sha256_file(feature_path),
        "rows": parquet.metadata.num_rows,
        "predictors": predictors,
        "first_reference": str(dates.min().date()),
        "last_reference": str(dates.max().date()),
        "horizon_months": 6,
        "runtime": {"python": platform.python_version(), "architecture": platform.machine(),
                    "packages": {name: importlib.metadata.version(name) for name in
                                 ("mlflow-skinny", "dvc", "numpy", "pandas", "pyarrow", "scikit-learn")}},
        "constraint_sha256": {
            name: sha256_file(root / "docker" / name)
            for name in ("constraints-py313.txt", "constraints-mlflow.txt")
        },
    }


def tracking_client():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri != "http://mlflow:5000":
        raise RuntimeError("Explicit internal tracking server URI required; no local fallback.")
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=uri)


def verify_tracking_record(client, run_id: str, payload: dict) -> None:
    run = client.get_run(run_id)
    if not run.info.artifact_uri.startswith("mlflow-artifacts:/"):
        raise RuntimeError("Artifacts must be served by the tracking server.")
    if run.data.tags.get("hydrosight.purpose") != payload["purpose"]:
        raise RuntimeError("Tracking purpose differs.")
    if run.data.metrics.get("observed_rows") != float(payload["rows"]):
        raise RuntimeError("Tracking metric differs.")
    if "git_commit" in payload and run.data.params.get("git_commit") != payload["git_commit"]:
        raise RuntimeError("Tracking provenance differs.")
    with TemporaryDirectory(prefix="hydrosight-tracking-") as directory:
        path = client.download_artifacts(run_id, "provenance.json", directory)
        if json.loads(Path(path).read_text(encoding="utf-8")) != payload:
            raise RuntimeError("Downloaded artifact differs from recorded provenance.")


def record_tracking_evidence(client, experiment_name: str, payload: dict) -> str:
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (experiment.experiment_id if experiment
                     else client.create_experiment(experiment_name))
    run = client.create_run(experiment_id, tags={
        "hydrosight.purpose": payload["purpose"], "hydrosight.model": "none",
    })
    run_id = run.info.run_id
    try:
        if "git_commit" in payload:
            client.log_param(run_id, "git_commit", payload["git_commit"])
            client.log_param(run_id, "dvc_lock_sha256", payload["dvc_lock_sha256"])
        client.log_metric(run_id, "observed_rows", payload["rows"])
        client.log_dict(run_id, payload, "provenance.json")
        verify_tracking_record(client, run_id, payload)
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id
