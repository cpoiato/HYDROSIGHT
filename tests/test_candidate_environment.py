"""Candidate environment contracts without a Docker engine or reserved evaluation."""
from pathlib import Path
import importlib.util
import tomllib

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "verify_environment", ROOT / "scripts/verify_environment.py"
)
environment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment)


def test_candidate_lock_has_one_version_per_distribution():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    locked = tomllib.loads((ROOT / "uv.lock").read_text())
    names = [package["name"] for package in locked["package"]]
    assert len(names) == len(set(names))
    assert project["project"]["name"] == "hydrosight"
    assert {"xgboost", "numpy", "pandas", "mlflow", "dvc", "torch"} <= set(names)
    assert (ROOT / ".python-version").read_text().strip() == "3.13.18"
    assert project["tool"]["uv"]["fork-strategy"] == "fewest"


def test_candidate_environment_mismatch_is_rejected(monkeypatch):
    monkeypatch.setattr(environment, "version", lambda _: "2.0")
    assert environment.verify_requirements("numpy==2.0") == 1
    with pytest.raises(RuntimeError, match="numpy"):
        environment.verify_requirements("numpy==1.0")
    with pytest.raises(RuntimeError, match="No locked dependencies"):
        environment.verify_requirements("# no dependencies")


def test_candidate_docker_is_separate_and_offline():
    docker = (ROOT / "docker/Dockerfile.candidate").read_text()
    assert "python:3.13.18-slim-bookworm" in docker
    assert "uv sync --locked" in docker
    assert "COPY pyproject.toml uv.lock .python-version" in docker
    workflow = (ROOT / ".github/workflows/candidate-environment.yaml").read_text()
    assert "--network none --read-only" in workflow
    assert "--ignore=tests/test_final_validation.py" in workflow
    assert "docker push" not in workflow
    compose = yaml.safe_load((ROOT / "compose.mlflow.candidate.yaml").read_text())
    assert compose["name"] == "hydrosight-mlflow-candidate"
    assert compose["volumes"]["postgres_data"]["name"] == "hydrosight-candidate-postgres"
    assert compose["volumes"]["mlflow_artifacts"]["name"] == "hydrosight-candidate-mlflow-artifacts"
