"""Prepare the active Colab interpreter from the shared lock, only if needed."""
import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_environment import ROOT, verify_requirements

UV_VERSION = "0.13.15"
RESTART_REQUIRED = 10


def prepare(*, gpu_detection=False):
    expected = (ROOT / ".python-version").read_text().strip()
    if ".".join(map(str, sys.version_info[:3])) != expected:
        raise RuntimeError(f"Select a Colab runtime with Python {expected}.")

    try:
        installed_uv = version("uv")
    except PackageNotFoundError:
        installed_uv = None
    if installed_uv != UV_VERSION:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", f"uv=={UV_VERSION}"],
            check=True,
        )

    export = [sys.executable, "-m", "uv", "export", "--locked",
              "--no-emit-project", "--format", "requirements-txt",
              "--python", sys.executable]
    if gpu_detection:
        export.extend(["--extra", "gpu-detection"])
    requirements = subprocess.check_output(
        [*export, "--no-hashes"], cwd=ROOT, text=True,
    )
    changed = False
    try:
        verify_requirements(requirements)
    except RuntimeError:
        # pip keeps already-satisfied versions; hashes come from the same lock.
        with tempfile.TemporaryDirectory() as temporary:
            locked = Path(temporary) / "requirements.txt"
            subprocess.run([*export, "--output-file", str(locked)], cwd=ROOT, check=True)
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--require-hashes",
                 "-r", str(locked)], check=True,
            )
        verify_requirements(requirements)
        changed = True

    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    print(f"Python {expected}; {verify_requirements(requirements)} locked distributions verified.")
    return RESTART_REQUIRED if changed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-detection", action="store_true")
    sys.exit(prepare(gpu_detection=parser.parse_args().gpu_detection))
