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
        "!docker/", "docker/**", "!docker/constraints-py313.txt", "!docker/verify_dependencies.py",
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

def test_real_data_service_is_separate_from_offline_tests():
    dvc = service("compose.dvc.yaml")
    assert dvc["read_only"] is True
    assert dvc["tmpfs"] == ["/tmp:mode=1777", "/var/tmp:mode=1777"]
    assert dvc["volumes"] == [{"type": "bind", "source": ".", "target": "/workspace"}]
    assert "network_mode" not in dvc
    assert dvc["environment"] == {
        "AWS_ACCESS_KEY_ID": None, "AWS_SECRET_ACCESS_KEY": None,
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    assert "env_file" not in dvc and "ports" not in dvc
    assert dvc["command"] == ["bash", "scripts/validate_docker_dvc.sh"]
    assert service("compose.test.yaml")["network_mode"] == "none"


def test_strict_dvc_validation_reuses_canonical_script_without_publication():
    entry = (ROOT / "scripts/validate_docker_dvc.sh").read_text()
    script = (ROOT / "scripts/verify_dvc_pipeline.sh").read_text()
    runner = (ROOT / "scripts/run_docker_tests.sh").read_text()
    assert "bash scripts/verify_dvc_pipeline.sh validate --force-reproduce" in entry
    assert "dvc pull -r r2" in script
    assert "repro_args=(--force --no-run-cache)" in script
    assert 'dvc repro "${repro_args[@]}"' in script
    assert "git diff --quiet HEAD --" in script
    assert "scripts/verify_eda_parity.py --scope all" in script
    assert "dvc push" not in entry + script + runner
    assert "HYDROSIGHT_R2_WRITE_" not in entry + runner
    assert 'override="compose.test.yaml"' in runner
    assert 'override="compose.dvc.yaml"' in runner


def test_compose_project_names_expand_to_valid_unique_names():
    """Exercise the actual Bash naming block in both modes, without Docker."""
    import os
    import re
    import subprocess

    runner = (ROOT / "scripts/run_docker_tests.sh").read_text()
    block = runner.split('project_prefix="hydrosight-test"', 1)[1]
    block = 'project_prefix="hydrosight-test"' + block.split(
        'export HYDROSIGHT_UID=', 1
    )[0]
    names = []
    for mode, prefix, override in (
        ("", "hydrosight-test", "compose.test.yaml"),
        ("--real-data", "hydrosight-dvc", "compose.dvc.yaml"),
    ):
        result = subprocess.check_output(
            ["bash", "-c", block + '\nprintf "%s\\n%s\\n%s\\n" "$project" "$override" "$$"'],
            env={**os.environ, "mode": mode}, text=True,
        )
        name, selected, pid = result.splitlines()
        assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name)
        assert name == f"{prefix}-{os.getuid()}-{pid}"
        assert selected == override
        names.append(name)
    assert len(set(names)) == 2


def test_python_base_reference_is_valid():
    """Catch malformed digest references before any Docker build."""
    import re

    dockerfile = (ROOT / "Dockerfile").read_text()
    bases = [line for line in dockerfile.splitlines()
             if line.startswith("FROM ") and line.endswith(" AS python-base")]
    assert len(bases) == 1
    assert re.fullmatch(
        r"FROM python:3\.13-slim-bookworm(?:@sha256:[0-9a-f]{64})? AS python-base",
        bases[0],
    ), "Use the reviewed Python base tag or a complete SHA-256 digest."


def test_docker_shell_scripts_parse():
    """Validate the actual Bash scripts even when Docker is not available."""
    import subprocess

    for name in ("run_docker_tests.sh", "validate_docker_dvc.sh", "verify_dvc_pipeline.sh", "run_dvc_ci.sh"):
        subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], check=True)


def test_container_username_resolves_for_unmapped_host_uid(monkeypatch):
    """Exercise Python username resolution without a passwd entry (macOS UID)."""
    import getpass
    import pwd

    base = service("compose.yaml")
    assert base["user"] == "${HYDROSIGHT_UID:-1000}:${HYDROSIGHT_GID:-1000}"
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.delenv(name, raising=False)

    def missing_uid(_uid):
        raise KeyError("uid not found")

    monkeypatch.setattr(pwd, "getpwuid", missing_uid)
    for name in ("USER", "LOGNAME"):
        assert base["environment"][name] == "hydrosight"
        monkeypatch.setenv(name, base["environment"][name])
    assert getpass.getuser() == "hydrosight"


def test_required_ci_uses_the_isolated_docker_runner():
    """Keep the same required check and prevent credential-bearing PR tests."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yaml").read_text())
    triggers = workflow.get("on", workflow.get(True))  # PyYAML YAML 1.1
    assert set(triggers) == {"push", "pull_request"}
    assert workflow["permissions"] == {"contents": "read", "packages": "read"}
    assert "env" not in workflow
    job = workflow["jobs"]["validate"]
    assert job["name"] == "Validate source code, tests and notebooks"
    assert job["runs-on"] == "ubuntu-24.04"
    assert job["env"] == {"DOCKER_DEFAULT_PLATFORM": "linux/amd64"}
    assert job["steps"][0]["with"]["persist-credentials"] is False
    assert job["steps"][-1]["run"] == "bash scripts/run_docker_tests.sh"
    source = (ROOT / ".github/workflows/ci.yaml").read_text()
    assert "secrets." not in source
    assert "pull_request_target" not in source
    assert "setup-python" not in source
    assert "--real-data" not in source
    assert "pip install" not in source
    assert "compose run --rm --no-deps --pull never -T workspace" in (
        ROOT / "scripts/run_docker_tests.sh"
    ).read_text()


def test_dependency_evidence_rejects_version_drift_and_missing_hashes():
    import importlib.util
    import pytest

    spec = importlib.util.spec_from_file_location("verify_dependencies", ROOT / "docker/verify_dependencies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    constraints = "sample-package==1.2\ntzdata==2026.6\n"
    report = {"install": [{"metadata": {"name": "sample_package", "version": "1.2"},
                           "download_info": {"archive_info": {"hashes": {"sha256": "a" * 64}}}}]}
    installed = {"sample_package": "1.2", "pip": "25.0"}
    assert module.verify(constraints, report, installed) == {
        "sample-package": {"version": "1.2", "sha256": "a" * 64}}
    with pytest.raises(ValueError, match="Dependency drift"):
        module.verify(constraints, report, {**installed, "sample_package": "1.3"})
    with pytest.raises(ValueError, match="Dependency drift"):
        module.verify(constraints, report, {**installed, "unexpected": "1.0"})
    with pytest.raises(ValueError, match="does not cover"):
        module.verify(constraints, {"install": []}, installed)
    report["install"][0]["download_info"]["archive_info"]["hashes"]["sha256"] = "invalid"
    with pytest.raises(ValueError, match="Invalid artifact evidence"):
        module.verify(constraints, report, installed)


def test_delivery_is_manual_and_validates_the_same_candidate():
    workflow = yaml.safe_load((ROOT / ".github/workflows/docker-image.yaml").read_text())
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["release"]
    assert job["if"] == "github.ref == 'refs/heads/main'"
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    checkout, build, validate, publish = job["steps"]
    assert checkout["with"]["persist-credentials"] is False
    assert [step["run"] for step in (build, validate, publish)] == [
        f"bash scripts/release_docker_image.sh {action}" for action in ("build", "validate", "publish")]
    assert validate["if"] == publish["if"] == "steps.candidate.outputs.needed == 'true'"
    assert set(publish["env"]) == {"HYDROSIGHT_GHCR_TOKEN"}
    assert "R2_WRITE" not in str(job)
    assert "validated-id" in (ROOT / "scripts/release_docker_image.sh").read_text()


def test_compose_inherits_reviewed_image_defaults():
    dockerfile = (ROOT / "Dockerfile").read_text()
    for key, value in {"HOME": "/tmp", "MPLCONFIGDIR": "/tmp/matplotlib",
                       "GIT_OPTIONAL_LOCKS": "0", "PYTHONDONTWRITEBYTECODE": "1"}.items():
        assert key not in service("compose.yaml")["environment"]
        assert f"{key}={value}" in dockerfile
