"""Shared candidate setup for notebooks 01–14; historical checkouts are not edited."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

from hydrosight.eda.notebook_checkout import NOTEBOOK_REVISIONS
from hydrosight.eda.notebook_runtime import assert_checkout

BRANCH = "refactor/course-simplification"
# Notebook 14's actual historical data checkout is distinct from the older V3 selector.
NB14_REVISION = "cc2b794ec49b633cd46a77f39e291c8072fac882"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def credentials():
    """Only the read-only R2 identity is accepted in either kernel."""
    names = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
    keys = ("HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY")
    if "google.colab" in sys.modules:
        from google.colab import userdata
        values = []
        for key in keys:
            try:
                values.append(userdata.get(key))
            except userdata.TimeoutException:
                print("Colab secret request timed out. Retrying once from the notebook UI.")
                values.append(userdata.get(key))
    else:
        values = [os.environ.get(key) for key in keys]
    if not all(values):
        raise RuntimeError("Missing read-only R2 credentials.")
    return dict(zip(names, values))


def initialize(project: Path, notebook_id: int):
    """Validate the active kernel, isolate locked data and namespace candidate caches."""
    if notebook_id not in range(1, 15):
        raise ValueError("Only notebooks 01–14 are supported.")
    worker = os.environ.get("HYDROSIGHT_COLAB_WORKER") == "1" and sys.prefix != sys.base_prefix
    if "google.colab" not in sys.modules and (sys.platform != "linux" or
            not (worker or os.environ.get("HYDROSIGHT_CONTAINER") == "1")):
        raise RuntimeError("Use the HYDROSIGHT Docker kernel or Google Colab.")
    project = project.resolve()
    if git(project, "branch", "--show-current") != BRANCH:
        raise RuntimeError(f"Open a clean checkout of {BRANCH}.")
    code_revision = git(project, "rev-parse", "HEAD")
    assert_checkout(project, code_revision)
    if not Path(__file__).resolve().is_relative_to(project / "src"):
        raise RuntimeError("Restart the kernel with the candidate source checkout.")
    gpu_detection = os.environ.get("HYDROSIGHT_GPU_DETECTION") == "1"
    command = [sys.executable, str(project / "scripts/verify_environment.py")]
    if gpu_detection:
        command.append("--gpu-detection")
    subprocess.run(command, check=True, cwd=project)
    # Colab must restart after installing the lock: metadata alone cannot
    # identify a scientific module imported before the installation.
    from importlib.metadata import version
    from packaging.version import Version
    distributions = {"sklearn": "scikit-learn", "numpy": "numpy", "pandas": "pandas",
                     "scipy": "scipy", "pyarrow": "pyarrow", "xgboost": "xgboost",
                     "catboost": "catboost", "lightgbm": "lightgbm", "shapely": "shapely",
                     "geopandas": "geopandas", "pyproj": "pyproj", "matplotlib": "matplotlib"}
    if gpu_detection:
        distributions["torch"] = "torch"
    for module, distribution in distributions.items():
        loaded = getattr(sys.modules.get(module), "__version__", None)
        if loaded is not None and Version(loaded) != Version(version(distribution)):
            raise RuntimeError(f"Restart the kernel: {module} was loaded before dependency setup.")

    lock_id = hashlib.sha256((project / "uv.lock").read_bytes()).hexdigest()
    base = Path(os.environ.get("HYDROSIGHT_CANDIDATE_WORKSPACE",
                              str(Path.home() / ".cache/hydrosight-candidate"))).resolve()
    # Keep the candidate tree out of any original checkout or historical Drive folder.
    if (base.is_relative_to(project) or "hydrosight-candidate" not in base.parts
            or any(part.casefold() == "hydrosight" for part in base.parts)):
        raise RuntimeError("Use a separate workspace directory named hydrosight-candidate.")
    # Code and lock identify every candidate run, independently of historic caches.
    run = base / f"{code_revision}-{lock_id}"
    snapshot_revision = NB14_REVISION if notebook_id == 14 else NOTEBOOK_REVISIONS[notebook_id]
    snapshot = run / "snapshots" / snapshot_revision
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    # Local clones retain the recorded Git/DVC snapshot without changing project Git metadata.
    if not snapshot.exists():
        subprocess.run(["git", "-C", str(project), "merge-base", "--is-ancestor",
                        snapshot_revision, code_revision], check=True)
        subprocess.run(["git", "clone", "--shared", "--no-checkout", "--single-branch",
                        "--branch", BRANCH, str(project), str(snapshot)], check=True)
        subprocess.run(["git", "-C", str(snapshot), "switch", "--detach",
                        snapshot_revision], check=True)
    assert_checkout(snapshot, snapshot_revision)

    from hydrosight.modeling import config
    if not Path(config.__file__).resolve().is_relative_to(project / "src"):
        raise RuntimeError("Restart the kernel: modeling code is from another checkout.")
    cache_base = Path(os.environ.get("HYDROSIGHT_CANDIDATE_CACHE_DIR", str(base))).resolve()
    if (cache_base.is_relative_to(project) or "hydrosight-candidate" not in cache_base.parts
            or any(part.casefold() == "hydrosight" for part in cache_base.parts)):
        raise RuntimeError("Use a separate candidate cache directory named hydrosight-candidate.")
    config.CACHE_ROOT = cache_base / run.name / "cache"
    config.CACHE_DIRS = {version: config.CACHE_ROOT / path.name
                         for version, path in config.CACHE_DIRS.items()}
    config.NOTEBOOK13_LOCAL_CACHE = config.CACHE_DIRS["V3"]
    print("Candidate code:", code_revision)
    print("Dependency lock:", lock_id)
    print("Data snapshot:", snapshot_revision)
    print("Candidate cache:", config.CACHE_ROOT)
    return snapshot, snapshot_revision


def retrieve_data(root, revision, targets):
    """Materialize only explicit locked targets, using read-only credentials."""
    assert_checkout(root, revision)
    env = {**os.environ, **credentials()}
    env.pop("AWS_SESSION_TOKEN", None)
    for target in dict.fromkeys(targets):
        subprocess.run([sys.executable, "-m", "dvc", "pull", "-r", "r2", target],
                       cwd=root, env=env, check=True)
    assert_checkout(root, revision)
