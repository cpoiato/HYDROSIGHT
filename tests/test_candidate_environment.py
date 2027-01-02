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


def test_candidate_pr_covers_operational_and_controller_changes():
    path = ROOT / ".github/workflows/candidate-environment.yaml"
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    paths = workflow["on"]["pull_request"]["paths"]
    assert workflow["permissions"] == {"contents": "read"}
    assert all((ROOT / item).is_file() for item in paths if "*" not in item)
    assert {
        "scripts/run_colab.py", "colab/00_HYDROSIGHT.ipynb", "tests/test_colab_controller.py",
        "tests/test_operational_catboost.py", "src/hydrosight/modeling/operational.py",
        "src/hydrosight/modeling/config.py", "src/hydrosight/modeling/data_preparation.py",
        "src/hydrosight/modeling/training.py",
    } <= set(paths)


def test_candidate_docker_is_separate_and_offline():
    docker = (ROOT / "docker/Dockerfile.candidate").read_text()
    assert "python:3.13.18-slim-bookworm" in docker
    assert "uv sync --locked" in docker
    assert "UV_CACHE_DIR=/tmp/hydrosight-uv-cache" in docker
    assert 'rm -rf "$UV_CACHE_DIR"' in docker
    assert "COPY pyproject.toml uv.lock .python-version" in docker
    workflow = (ROOT / ".github/workflows/candidate-environment.yaml").read_text()
    assert '--user "$(id -u):$(id -g)"' in workflow
    assert "safe.directory" not in workflow
    assert "--network none --read-only" in workflow
    assert "--ignore=tests/test_final_validation.py" in workflow
    assert "docker push" not in workflow
    compose = yaml.safe_load((ROOT / "compose.mlflow.candidate.yaml").read_text())
    assert compose["name"] == "hydrosight-mlflow-candidate"
    assert compose["volumes"]["postgres_data"]["name"] == "hydrosight-candidate-postgres"
    assert compose["volumes"]["mlflow_artifacts"]["name"] == "hydrosight-candidate-mlflow-artifacts"


def test_candidate_compose_uses_linux_kernel_and_separate_volume():
    compose = yaml.safe_load((ROOT / "compose.candidate.yaml").read_text())
    assert compose["name"] == "hydrosight-candidate"
    workspace = compose["services"]["workspace"]
    assert workspace["platform"] == "linux/amd64"
    assert workspace["build"]["dockerfile"] == "docker/Dockerfile.candidate"
    assert workspace["ports"] == ["127.0.0.1:8888:8888"]
    assert workspace["volumes"] == [".:/workspace", "candidate_workspace:/hydrosight-candidate"]
    assert workspace["command"][:2] == ["jupyter", "server"]
    assert "HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID" not in workspace["environment"]
    runner = (ROOT / "scripts/run_docker_dev.sh").read_text()
    assert "compose.candidate.yaml" in runner and "--historical" in runner
    assert runner.index("compose.candidate.yaml") < runner.index("approved-only")
    names = {p["name"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    assert {"ipykernel", "jupyter-server"} <= names


def test_candidate_snapshot_and_cache_are_isolated(tmp_path, monkeypatch):
    import subprocess
    import sys
    from hydrosight.eda import candidate_notebook as setup
    from hydrosight.modeling import config

    project = tmp_path / "project"
    project.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(project), *args], text=True).strip()
    git("init", "-b", setup.BRANCH)
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (project / "dvc.lock").write_text("historical snapshot")
    git("add", ".")
    git("commit", "-m", "snapshot")
    revision = git("rev-parse", "HEAD")
    (project / "dvc.lock").write_text("candidate snapshot")
    (project / "uv.lock").write_text("test-only lock")
    git("add", ".")
    git("commit", "-m", "candidate")
    code = git("rev-parse", "HEAD")
    monkeypatch.setattr(setup, "__file__", str(project / "src/hydrosight/eda/candidate_notebook.py"))
    monkeypatch.setitem(setup.NOTEBOOK_REVISIONS, 1, revision)
    monkeypatch.setenv("HYDROSIGHT_CONTAINER", "1")
    monkeypatch.setenv("HYDROSIGHT_CANDIDATE_WORKSPACE", str(tmp_path / "hydrosight-candidate"))
    monkeypatch.delenv("HYDROSIGHT_CANDIDATE_CACHE_DIR", raising=False)
    monkeypatch.setattr(config, "__file__", str(project / "src/hydrosight/modeling/config.py"))
    monkeypatch.setattr(config, "CACHE_ROOT", config.CACHE_ROOT)
    monkeypatch.setattr(config, "CACHE_DIRS", config.CACHE_DIRS)
    monkeypatch.setattr(config, "NOTEBOOK13_LOCAL_CACHE", config.NOTEBOOK13_LOCAL_CACHE)
    original = subprocess.run
    verified = []
    def run(command, *args, **kwargs):
        if command[0] == sys.executable and "verify_environment.py" in str(command[1]):
            verified.append(command)
            return subprocess.CompletedProcess(command, 0)
        return original(command, *args, **kwargs)
    monkeypatch.setattr(subprocess, "run", run)
    root, pinned = setup.initialize(project, 1)
    assert pinned == revision
    assert root != project and (root / "dvc.lock").read_text() == "historical snapshot"
    assert git("rev-parse", "HEAD") == code
    assert (project / "dvc.lock").read_text() == "candidate snapshot"
    assert setup.initialize(project, 1) == (root, pinned)
    assert len(verified) == 2
    assert code in str(config.CACHE_ROOT) and config.CACHE_ROOT.is_relative_to(tmp_path)
    assert config.NOTEBOOK13_LOCAL_CACHE == config.CACHE_DIRS["V3"]


def test_candidate_rejects_local_kernel_and_missing_credentials(tmp_path, monkeypatch):
    from hydrosight.eda import candidate_notebook as setup
    monkeypatch.delenv("HYDROSIGHT_CONTAINER", raising=False)
    with pytest.raises(RuntimeError, match="Docker kernel"):
        setup.initialize(tmp_path, 1)
    monkeypatch.delenv("HYDROSIGHT_R2_READ_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY", raising=False)
    with pytest.raises(RuntimeError, match="read-only R2 credentials"):
        setup.credentials()
    with pytest.raises(ValueError, match="01–14"):
        setup.initialize(tmp_path, 15)


def test_reported_colab_conflicts_are_resolved():
    from packaging.requirements import Requirement
    locked = tomllib.loads((ROOT / "uv.lock").read_text())
    versions = {package["name"]: package["version"] for package in locked["package"]}
    # Requirements reported by the actual Colab pip check, not a complete
    # inventory of the hosted runtime. The real runtime must also pass pip check.
    requirements = [
        "google-auth==2.63.1", "ipykernel==6.17.1", "ipython==7.34.0",
        "jupyter-server==2.21.1", "pandas==2.2.3", "tornado==6.6.1",
        "protobuf>=5.29.1,<7", "cachetools>=4.2.1,<7",
        "opentelemetry-api>=1.39,<=1.45.2",
        "opentelemetry-sdk>=1.39,<=1.45.2", "numpy>=1.22,<2.5",
        "cryptography>=50.0.0", "jupyter-client<8",
        "opentelemetry-proto==1.46.1", "atpublic>=2.3,<6",
        "tomlkit>=0.12.0,<0.15.0", "jupyter-client>=5.2.0,<8.0",
        "atpublic>=5.1,<6", "cryptography>=50.0.2", "rich>=12,<14",
        "fsspec<=2026.6.0", "decorator>=4.0.2,<5",
    ]
    for value in requirements:
        requirement = Requirement(value)
        assert requirement.specifier.contains(versions[requirement.name]), value
    assert "jedi" in versions


@pytest.mark.parametrize("status, replaced", [(0, False), (10, False), (10, True), (1, False)])
def test_colab_restart_only_for_replaced_loaded_files(tmp_path, monkeypatch, status, replaced):
    import subprocess
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import prepare_colab as setup

    path = tmp_path / "loaded.py"
    path.write_text("old")
    monkeypatch.setitem(sys.modules, "loaded", SimpleNamespace(__file__=str(path)))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "hydrosight", raising=False)
    stop = Mock()
    monkeypatch.setattr(setup.os, "kill", stop)

    def run(command):
        if replaced:
            path.write_text("updated")
        return subprocess.CompletedProcess(command, status)

    monkeypatch.setattr(setup.subprocess, "run", run)
    if replaced:
        with pytest.raises(RuntimeError, match="Restart"):
            setup.prepare_kernel()
    elif status == 1:
        with pytest.raises(subprocess.CalledProcessError):
            setup.prepare_kernel()
    else:
        setup.prepare_kernel()
    assert stop.call_count == int(replaced)


def test_all_notebooks_prepare_before_project_import():
    import json
    from scripts.sync_notebook_bootstrap import bootstrap
    paths = sorted((ROOT / "src/hydrosight/eda/notebooks").rglob("*.ipynb"))
    assert len(paths) == 16
    for path in paths:
        number = int(path.name.split("_", 1)[0])
        cells = json.loads(path.read_text())["cells"]
        code = "".join(next(c["source"] for c in cells if c["cell_type"] == "code"))
        assert code == bootstrap(number)
        assert "runner.DirectSession(" in code and "runner.attach_direct_session(" in code
        assert "--single-branch" in code and "prepare_kernel()" not in code


def test_colab_read_secret_timeout_retries_once(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock
    from hydrosight.eda.candidate_notebook import credentials

    colab = ModuleType("google.colab")
    get = Mock(side_effect=[TimeoutError(), "reader", "secret"])
    colab.userdata = SimpleNamespace(get=get, TimeoutException=TimeoutError)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    assert credentials() == {"AWS_ACCESS_KEY_ID": "reader", "AWS_SECRET_ACCESS_KEY": "secret"}
    assert get.call_count == 3
    get.side_effect = [TimeoutError(), TimeoutError()]
    with pytest.raises(TimeoutError):
        credentials()
    assert get.call_count == 5
