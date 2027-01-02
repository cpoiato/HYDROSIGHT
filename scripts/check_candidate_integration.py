"""Check pinned development evidence or native CatBoost in disposable services."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from mlflow import MlflowClient
import psycopg2

from hydrosight.modeling import import_development as exchange

DIGEST = "7640fc6c74c79a9973b01762313d1dda64b3cd347268d574294d99b73d183723"
CBM_DIGEST = "5f7ac88db36e544fbda6dab642399c61a0762f3deb5eb8be700b5c01d40231c2"
CBM_MD5 = "c8b06d6f56c3049768af104aa8070ce9"
URI = "http://127.0.0.1:5000"
DATABASE = "postgresql+psycopg2://mlflow@db:5432/mlflow"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True)


def readback(client, root, bundle):
    experiment = client.get_experiment_by_name(exchange.EXPERIMENT)
    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    require(len(runs) == 64, "Expected 64 development runs")
    by_key = {run.data.tags[exchange.IMPORT_ID_TAG]: run for run in runs}
    require(len(by_key) == 64, "Duplicate import IDs")
    metadata = {k: v for k, v in bundle.items() if k != "records"}
    for row in bundle["records"]:
        evidence = {**metadata, "candidate": row}
        key = exchange.identity(evidence)
        run = by_key[key]
        require(run.info.status == "FINISHED", "Incomplete run")
        require(run.data.metrics == row["metrics"], "Metric mismatch")
        config = row["configuration"]
        params = dict(model=row["model"], feature_set=row["features"], **bundle["protocol"])
        if config:
            params["feature_count"] = len(config["feature_columns"])
            params.update({f"estimator.{k}": v for k, v in config["estimator_parameters"].items()})
        require(run.data.params == {k: str(v) for k, v in params.items()}, "Parameter mismatch")
        inventory = "retrospective" if "infra_diameter_weighted_mean" in config.get("feature_columns", []) else "none"
        for name, expected in {
            "hydrosight.inventory": inventory,
            "hydrosight.phase": "development",
            "hydrosight.source": "notebook_14",
            "hydrosight.evidence_source": bundle["source"],
            "hydrosight.code_revision": bundle["code_revision"],
            "hydrosight.dataset_fingerprint": bundle["dataset_fingerprint"],
        }.items():
            require(run.data.tags.get(name) == expected, f"Tag mismatch: {name}")
        with tempfile.TemporaryDirectory(dir=root) as destination:
            path = client.download_artifacts(run.info.run_id, "candidate_evidence.json", destination)
            require(json.loads(Path(path).read_text()) == evidence, "Artifact mismatch")
    return {r.info.run_id for r in runs}


def check_native_registry(path, root):
    """Register the reviewed bytes locally, then replay the registry call."""
    import mlflow.catboost
    from hydrosight.modeling import config, import_final_models, operational, tracking

    package = root / "model"
    operational.package_catboost(path, package, expected_sha256=CBM_DIGEST)
    tracker = tracking.Tracking(URI)
    name = "HYDROSIGHT-disposable-CatBoost"
    tags = {import_final_models.IMPORT_TAG: CBM_DIGEST, "production_approved": "false"}
    experiment = tracker.get_or_create_experiment(name)
    with tracker.run(experiment, "Notebook 16 compatibility", tags=tags) as run_id:
        tracker.log_artifacts(run_id, package, artifact_path="model")
    client = tracker.client
    run = client.get_run(run_id)
    require(run.info.status == "FINISHED", "Incomplete artifact run")
    source = run.info.artifact_uri.rstrip("/") + "/model"
    for _ in range(2):
        version = import_final_models.registered_version(
            tracker, name, CBM_DIGEST, run_id, source, tags)
        require(version == "1", "Unexpected registry version")
    require(run.data.tags.get("production_approved") == "false"
            and client.get_model_version(name, version).tags.get("production_approved") == "false",
            "Unexpected approval state")
    require(not client.get_registered_model(name).aliases, "Unexpected model alias")
    with tempfile.TemporaryDirectory(dir=root) as target:
        recovered = Path(client.download_artifacts(run_id, "model", target))
        for filename in ("catboost.cbm", "MLmodel"):
            require((recovered / filename).read_bytes() == (package / filename).read_bytes(),
                    f"Registry artifact mismatch: {filename}")
        model = mlflow.catboost.load_model(str(recovered))
        features = config.final_candidate_features(config.OPERATIONAL_CATBOOST)
        require(model.feature_names_ == list(features), "Unexpected predictor order")
    print("PASS: exact CBM and metadata, native reload, one registry version, no aliases", flush=True)


def main(source, *, after_native_registry=None):
    require(os.environ.get("PGHOST") == "db" and os.environ.get("PGUSER") == "mlflow"
            and os.environ.get("PGDATABASE") == "mlflow" and os.environ.get("PGPASSWORD"),
            "Expected only the disposable Compose database")
    source = Path(source)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(digest in (DIGEST, CBM_DIGEST), "Unexpected evidence digest")
    native = digest == CBM_DIGEST
    if not native:
        bundle = json.loads(raw)
        exchange.validate(bundle)
    with tempfile.TemporaryDirectory(prefix="hydrosight-78-") as temp:
        root = Path(temp)
        repo = root / "dvc"
        repo.mkdir()
        run("git", "init", "-q", cwd=repo)
        run("dvc", "init", cwd=repo)
        path = repo / ("catboost.cbm" if native else "evidence.json")
        path.write_bytes(raw)
        run("dvc", "add", path.name, cwd=repo)
        expected = CBM_MD5 if native else "5296e163da3169ba93b30adbdf5156e9"
        require(expected in path.with_suffix(path.suffix + ".dvc").read_text(),
                "Unexpected DVC MD5")
        path.unlink()
        run("dvc", "checkout", cwd=repo)
        require(path.read_bytes() == raw, "DVC recovery mismatch")
        print("PASS: real offline DVC recovery and SHA-256", flush=True)
        with psycopg2.connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM information_schema.tables WHERE table_schema = 'public'")
            require(cursor.fetchone()[0] == 0, "Database is not empty")
        os.environ["MLFLOW_TRACKING_URI"] = URI
        # The server and client share a container; no host port is exposed.
        with (root / "server.log").open("w") as log:
            server = subprocess.Popen(
                [sys.executable, "-m", "mlflow", "server", "--backend-store-uri", DATABASE,
                 "--serve-artifacts", "--artifacts-destination", str(root / "artifacts"),
                 "--default-artifact-root", "mlflow-artifacts:/", "--host", "127.0.0.1",
                 "--port", "5000", "--workers", "1"], stdout=log, stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(120):
                    require(server.poll() is None, "Disposable MLflow exited before health check")
                    try:
                        with urlopen(URI + "/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError("Disposable MLflow did not become healthy")
                if native:
                    check_native_registry(path, root)
                    counts = {"runs": 1, "registered_models": 1, "model_versions": 1}
                else:
                    require(exchange.import_bundle(path, DIGEST) == (64, 0), "First import failed")
                    client = MlflowClient(tracking_uri=URI, registry_uri=URI)
                    ids = readback(client, root, bundle)
                    path.unlink()
                    run("dvc", "checkout", cwd=repo)
                    require(path.read_bytes() == raw, "Second recovery mismatch")
                    require(exchange.import_bundle(path, DIGEST) == (0, 64), "Import was not idempotent")
                    require(readback(client, root, bundle) == ids, "Run IDs changed")
                    counts = {"runs": 64, "metrics": 1664, "params": 2016,
                              "registered_models": 0, "model_versions": 0}
                with psycopg2.connect() as connection, connection.cursor() as cursor:
                    for table, expected in counts.items():
                        cursor.execute(f"SELECT count(*) FROM {table}")
                        require(cursor.fetchone()[0] == expected, f"Unexpected row count: {table}")
                if native and after_native_registry is not None:
                    after_native_registry(URI, root)
                if not native:
                    print("PASS: 64 created, 64 reused, all metrics, parameters, tags and artifacts verified; no registration or promotion", flush=True)
            finally:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    require(source.read_bytes() == raw, "Source evidence changed")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: check_candidate_integration.py EVIDENCE")
    main(sys.argv[1])
