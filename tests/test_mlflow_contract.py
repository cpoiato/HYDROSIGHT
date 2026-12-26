"""Tracking infrastructure contracts; synthetic values are test fixtures only."""
import hashlib
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return yaml.safe_load((ROOT / name).read_text())


def test_tracking_services_do_not_change_existing_dvc_or_offline_service():
    common = load("compose.mlflow.yaml")
    services = common["services"]
    assert services["workspace"]["build"]["target"] == "training"
    assert services["workspace"]["environment"] == {"MLFLOW_TRACKING_URI": "http://mlflow:5000"}
    assert services["mlflow"]["build"]["target"] == "mlflow-server"
    assert "ports" not in services["mlflow-db"] and "ports" not in services["mlflow"]
    assert common["networks"]["mlflow-backend"]["internal"] is True
    assert services["mlflow-db"]["volumes"] == ["mlflow-db-data:/var/lib/postgresql/data"]
    assert "AWS_ACCESS_KEY_ID" not in services["mlflow"]["environment"]
    assert load("compose.yaml")["services"]["workspace"]["build"]["target"] == "development"
    assert "mlflow" not in load("compose.dvc.yaml")["services"]


def test_r2_is_dev_only_and_test_storage_is_isolated():
    dev = load("compose.mlflow.dev.yaml")["services"]["mlflow"]
    test = load("compose.mlflow.test.yaml")
    assert dev["ports"] == ["127.0.0.1:5000:5000"]
    assert dev["environment"]["MLFLOW_ARTIFACTS_DESTINATION"] == "s3://hydrosight-mlflow-dev/artifacts"
    assert "HYDROSIGHT_MLFLOW_R2_" in dev["environment"]["AWS_ACCESS_KEY_ID"]
    assert "HYDROSIGHT_R2_WRITE" not in str(dev)
    assert test["networks"]["default"]["internal"] is True
    assert test["services"]["mlflow"]["environment"] == {
        "HYDROSIGHT_MLFLOW_TEST_MODE": "true",
        "MLFLOW_ARTIFACTS_DESTINATION": "file:///opt/hydrosight/mlflow-test-artifacts",
    }
    assert test["services"]["workspace"]["volumes"][0]["read_only"] is True
    assert "AWS_ACCESS_KEY_ID" not in str(test)
    assert ".env.mlflow" in (ROOT / ".gitignore").read_text()


def test_ci_tracking_test_has_no_cloud_credentials():
    ci = load(".github/workflows/ci.yaml")["jobs"]["mlflow"]
    assert ci["steps"][-1]["run"] == "bash scripts/run_mlflow_tests.sh"
    assert "secrets." not in str(ci)
    subprocess.run(["bash", "-n", str(ROOT / "scripts/run_mlflow_tests.sh")], check=True)


def test_tracking_client_rejects_implicit_local_file_store(monkeypatch):
    from hydrosight.mlops import tracking

    # Validate before importing optional tracking dependencies in ordinary CI.
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(RuntimeError, match="Explicit internal tracking server"):
        tracking.tracking_client()


def test_sha256_uses_actual_file_bytes(tmp_path):
    from hydrosight.mlops.tracking import sha256_file

    path = tmp_path / "test-only"
    path.write_bytes(b"test fixture")
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()
