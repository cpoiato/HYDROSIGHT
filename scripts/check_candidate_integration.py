"""Verify the pinned development exchange inside a disposable Docker project."""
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


def main(source):
    require(os.environ.get("PGHOST") == "db" and os.environ.get("PGUSER") == "mlflow"
            and os.environ.get("PGDATABASE") == "mlflow" and os.environ.get("PGPASSWORD"),
            "Expected only the disposable Compose database")
    source = Path(source)
    raw = source.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "Unexpected course-v1 evidence digest")
    bundle = json.loads(raw)
    exchange.validate(bundle)
    with tempfile.TemporaryDirectory(prefix="hydrosight-78-") as temp:
        root = Path(temp)
        repo = root / "dvc"
        repo.mkdir()
        run("git", "init", "-q", cwd=repo)
        run("dvc", "init", cwd=repo)
        path = repo / "evidence.json"
        path.write_bytes(raw)
        run("dvc", "add", path.name, cwd=repo)
        require("5296e163da3169ba93b30adbdf5156e9" in (repo / "evidence.json.dvc").read_text(),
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
                require(exchange.import_bundle(path, DIGEST) == (64, 0), "First import failed")
                client = MlflowClient(tracking_uri=URI, registry_uri=URI)
                ids = readback(client, root, bundle)
                path.unlink()
                run("dvc", "checkout", cwd=repo)
                require(path.read_bytes() == raw, "Second recovery mismatch")
                require(exchange.import_bundle(path, DIGEST) == (0, 64), "Import was not idempotent")
                require(readback(client, root, bundle) == ids, "Run IDs changed")
                with psycopg2.connect() as connection, connection.cursor() as cursor:
                    for table, expected in (("runs", 64), ("metrics", 1664), ("params", 2016),
                                            ("registered_models", 0), ("model_versions", 0)):
                        cursor.execute(f"SELECT count(*) FROM {table}")
                        require(cursor.fetchone()[0] == expected, f"Unexpected row count: {table}")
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
        raise SystemExit("Usage: check_candidate_integration.py /evidence.json")
    main(sys.argv[1])
