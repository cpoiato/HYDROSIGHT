"""Validate the committed project in the isolated Docker test workspace."""

from __future__ import annotations

import importlib.metadata
import os
import platform
from pathlib import Path
import subprocess
import sys

import nbformat


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if os.getuid() == 0:
        raise RuntimeError("Docker tests must not run as root.")
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Expected Python 3.13.")
    if (ROOT / ".dvc/config.local").exists() or (ROOT / ".dvc/cache").exists():
        raise RuntimeError("The test checkout must not contain local DVC configuration or cache.")
    forbidden = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                 "HYDROSIGHT_R2_READ_ACCESS_KEY_ID", "HYDROSIGHT_R2_READ_SECRET_ACCESS_KEY",
                 "HYDROSIGHT_R2_WRITE_ACCESS_KEY_ID", "HYDROSIGHT_R2_WRITE_SECRET_ACCESS_KEY")
    if any(os.environ.get(key) for key in forbidden):
        raise RuntimeError("Credentials must not be passed to isolated Docker tests.")

    print(f"Architecture: {platform.machine()}", flush=True)
    print(f"Python: {sys.version.split()[0]}", flush=True)
    for name in ("dvc", "dvc-s3", "numpy", "pandas", "geopandas", "shapely",
                 "pyogrio", "pyproj", "pyarrow", "pytest", "nbformat"):
        print(f"{name}: {importlib.metadata.version(name)}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True, cwd=ROOT)
    subprocess.run(["git", "rev-parse", "HEAD"], check=True, cwd=ROOT)
    subprocess.run(["dvc", "--version"], check=True, cwd=ROOT)

    # Compile without writing bytecode to the read-only workspace.
    for path in sorted((ROOT / "src/hydrosight").rglob("*.py")):
        compile(path.read_bytes(), str(path), "exec")
    print("PASS: Python source syntax", flush=True)

    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        check=True, cwd=ROOT,
    )

    # Same structural validation as ordinary CI; inventory is enforced by tests.
    for path in sorted((ROOT / "src/hydrosight/eda/notebooks").glob("*.ipynb")):
        nbformat.validate(nbformat.read(path, as_version=4))
        print(f"PASS: {path.name}", flush=True)

    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], check=True, cwd=ROOT)
    print("PASS: isolated development/test validation", flush=True)


if __name__ == "__main__":
    main()
