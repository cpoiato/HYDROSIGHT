"""Local configuration contracts. Docker execution is validated separately."""
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def service(filename):
    return yaml.safe_load((ROOT / filename).read_text())["services"]["workspace"]


def test_dependency_image_context_is_allowlisted():
    rules = [line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    assert rules == [
        "**", "!Dockerfile", "!requirements-eda.txt", "!requirements-dev.txt",
        "!docker/", "docker/**", "!docker/constraints-py313.txt",
    ]
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY . " not in dockerfile
    assert "USER hydrosight" in dockerfile
    assert "FROM python-base AS development" in dockerfile


def test_test_service_is_read_only_and_offline():
    base = service("compose.yaml")
    test = service("compose.test.yaml")
    assert base["build"]["target"] == "development"
    assert base["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in base["security_opt"]
    assert "ports" not in base and "env_file" not in base
    assert test["network_mode"] == "none"
    assert test["read_only"] is True
    assert test["tmpfs"] == ["/tmp:mode=1777"]
    assert test["volumes"] == [
        {"type": "bind", "source": ".", "target": "/workspace", "read_only": True}
    ]
    assert "environment" not in test and "env_file" not in test
    assert test["command"] == ["python", "scripts/validate_docker_dev.py"]


def test_development_is_explicitly_separate_from_test():
    dev = service("compose.dev.yaml")
    assert dev["volumes"] == [
        {"type": "bind", "source": ".", "target": "/workspace"}
    ]
    assert dev["command"] == ["bash"]
    assert "ports" not in dev
    requirements = (ROOT / "requirements-dev.txt").read_text()
    assert "-r requirements-eda.txt" in requirements
    assert "-c docker/constraints-py313.txt" in requirements
    assert "pyOpenSSL==25.3.0" in requirements
